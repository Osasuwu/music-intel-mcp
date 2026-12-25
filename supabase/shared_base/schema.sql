-- The shared embedding base (docs/domain/shared-embedding-base.md, #265).
--
-- Apply it whole, once, to an empty project of its own (SQL editor or psql).
-- It ends by printing the owner's code. That is the only time the code can be
-- read: the base keeps its hash.
--
-- How it is closed. The key inside the collector app is public by design, so
-- nothing may rest on it. All tables live in the schema `base`, which the REST
-- API does not serve and the public roles cannot use. The only way in is the
-- functions below. Each one takes a personal code, looks up what that code may
-- do, and does no more than that.

create schema base;

create table base.settings (
    only_row        boolean primary key default true check (only_row),
    min_app_version text    not null default '0.0.0',
    max_records     integer not null default 45000,  -- ~9.5 KB each; the free plan ends at 500 MB
    link_days       integer not null default 30
);
insert into base.settings default values;

-- Embedding spaces the base accepts. Vectors of different spaces cannot be compared.
create table base.model_versions (
    model_version text primary key
);
insert into base.model_versions values ('discogs-effnet-bsdynamic-1+rms-norm+essentia-mel-v2');

-- No names here: who is behind an id is written only on the owner's PC.
create table base.contributors (
    id          bigint generated always as identity primary key,
    code_hash   text    not null unique,
    role        text    not null check (role in ('friend', 'owner')),
    daily_quota integer not null check (daily_quota > 0),
    revoked     boolean not null default false,
    used_on     date    not null default current_date,
    used_today  integer not null default 0
);

-- Track-level facts only: no contributor, no time. `content_hash` makes a
-- repeated upload the same row, whatever is null in the window columns.
create table base.records (
    id             bigint generated always as identity primary key,
    content_hash   text   not null unique,
    track_key      text   not null check (length(track_key) between 3 and 700),
    title          text   check (length(title) between 1 and 300),
    artist         text   check (length(artist) between 1 and 300),
    embedding      bytea  not null check (octet_length(embedding) = 2560),  -- 1280 x float16 LE
    fingerprint    bytea  check (octet_length(fingerprint) between 4 and 8192
                                 and octet_length(fingerprint) % 4 = 0),    -- uint32 LE
    model_version  text   not null references base.model_versions,
    capture_source text   not null check (capture_source in ('live', 'replay', 'stream_decode')),
    window_start_s real   check (window_start_s >= 0 and window_start_s < 36000),
    window_len_s   real   check (window_len_s > 0 and window_len_s < 36000),
    gain_mode      text   not null check (gain_mode = 'window_rms'),
    app_version    text   not null check (app_version ~ '^[0-9A-Za-z.+-]{1,40}$')
);
create index records_track_key_idx on base.records (track_key);

-- Who sent a row, for a limited time: long enough to take back the rows of a
-- faulty build or of a person who leaves. Once expired, nobody can tell.
create table base.links (
    record_id      bigint primary key references base.records on delete cascade,
    contributor_id bigint not null references base.contributors on delete cascade,
    expires_on     date   not null
);
create index links_contributor_idx on base.links (contributor_id);

-- Ids of deleted rows, so that a copy of the base can delete them too.
create table base.deletions (
    seq       bigint generated always as identity primary key,
    record_id bigint not null
);

alter table base.settings       enable row level security;
alter table base.model_versions enable row level security;
alter table base.contributors   enable row level security;
alter table base.records        enable row level security;
alter table base.links          enable row level security;
alter table base.deletions      enable row level security;
revoke all on schema base from public;
revoke all on all tables in schema base from public;


-- ---------------------------------------------------------------- helpers --

create function base.hash_code(p_code text) returns text
language sql immutable set search_path = ''
as $$ select encode(sha256(convert_to(p_code, 'UTF8')), 'hex') $$;

-- The contributor behind a code, locked for the rest of the call, so that two
-- calls with one code cannot spend the same quota. Null for an unknown code
-- and for a revoked one: the caller is not told which.
create function base.contributor_for(p_code text) returns base.contributors
language sql set search_path = ''
as $$
    select c from base.contributors c
    where c.code_hash = base.hash_code(p_code) and not c.revoked
    for update
$$;

create function base.owner_for(p_code text) returns base.contributors
language plpgsql set search_path = ''
as $$
declare
    v_caller base.contributors := base.contributor_for(p_code);
begin
    if v_caller.role is distinct from 'owner' then
        raise exception 'not allowed' using errcode = '42501';
    end if;
    return v_caller;
end $$;

create function base.expire_links() returns void
language sql set search_path = ''
as $$ delete from base.links where expires_on < current_date $$;

-- Deletes the rows a contributor sent that are still linked to them.
create function base.delete_linked(p_contributor bigint) returns integer
language plpgsql set search_path = ''
as $$
declare
    v_count integer;
begin
    with gone as (
        delete from base.records r using base.links l
        where l.record_id = r.id and l.contributor_id = p_contributor
        returning r.id
    ), noted as (
        insert into base.deletions (record_id) select id from gone returning 1
    )
    select count(*) into v_count from noted;
    return v_count;
end $$;

-- A float16 is infinite or NaN when all five exponent bits are set.
create function base.is_finite_f16(p_vector bytea) returns boolean
language sql immutable set search_path = ''
as $$
    select not exists (
        select from generate_series(1, octet_length(p_vector) - 1, 2) i
        where get_byte(p_vector, i) & 124 = 124
    )
$$;

-- Stores one record, or says why not. Null means taken.
create function base.store_record(
    p_caller base.contributors, p_app_version text, p_record jsonb
) returns text
language plpgsql set search_path = ''
as $$
declare
    v_row   base.records;
    v_id    bigint;
    v_extra jsonb := p_record - array[
        'track_key', 'title', 'artist', 'embedding', 'fingerprint', 'model_version',
        'capture_source', 'window_start_s', 'window_len_s', 'gain_mode'];
begin
    -- A client that sends a field the base does not know is sending something
    -- its user was not told about.
    if v_extra <> '{}'::jsonb then
        return 'unknown_field';
    end if;

    v_row.track_key      := p_record ->> 'track_key';
    v_row.title          := p_record ->> 'title';
    v_row.artist         := p_record ->> 'artist';
    v_row.embedding      := decode(p_record ->> 'embedding', 'base64');
    v_row.fingerprint    := decode(p_record ->> 'fingerprint', 'base64');
    v_row.model_version  := p_record ->> 'model_version';
    v_row.capture_source := p_record ->> 'capture_source';
    v_row.window_start_s := (p_record ->> 'window_start_s')::real;
    v_row.window_len_s   := (p_record ->> 'window_len_s')::real;
    v_row.gain_mode      := p_record ->> 'gain_mode';

    -- A friend's app has no ids, only the title and artist Spotify shows. A
    -- record of theirs under a Spotify, ISRC or MusicBrainz id is not from it.
    if p_caller.role = 'friend' and (
        v_row.track_key not like 'name:%' or v_row.capture_source <> 'live'
    ) then
        return 'not_allowed';
    end if;
    if v_row.embedding is null or not base.is_finite_f16(v_row.embedding) then
        return 'bad_embedding';
    end if;

    v_row.content_hash := encode(sha256(
        v_row.embedding || convert_to(v_row.track_key, 'UTF8')), 'hex');

    -- Several captures of one track are worth having, they check each other,
    -- but a much-played track must not fill the base. The caller is not told:
    -- it would learn what others listen to.
    if (
        select count(*) from base.records r
        where r.track_key = v_row.track_key
          and r.model_version = v_row.model_version
          and r.capture_source = v_row.capture_source
          and r.window_start_s is not distinct from v_row.window_start_s
          and r.window_len_s is not distinct from v_row.window_len_s
    ) >= 3 then
        return null;
    end if;

    insert into base.records (
        content_hash, track_key, title, artist, embedding, fingerprint, model_version,
        capture_source, window_start_s, window_len_s, gain_mode, app_version
    ) values (
        v_row.content_hash, v_row.track_key, v_row.title, v_row.artist, v_row.embedding,
        v_row.fingerprint, v_row.model_version, v_row.capture_source, v_row.window_start_s,
        v_row.window_len_s, v_row.gain_mode, p_app_version
    )
    on conflict (content_hash) do nothing
    returning id into v_id;

    if v_id is not null then
        insert into base.links (record_id, contributor_id, expires_on)
        select v_id, p_caller.id, current_date + s.link_days from base.settings s;
    end if;
    return null;
exception
    -- A value outside the table's checks, a missing field, text that is not a number or base64.
    when check_violation or not_null_violation or data_exception then
        return 'bad_value';
end $$;


-- ------------------------------------------------ what a friend's app calls --

-- Is this code good, and is this app new enough? Asked at start and once a day.
create function public.shared_hello(p_code text) returns jsonb
language plpgsql security definer set search_path = ''
as $$
declare
    v_caller base.contributors := base.contributor_for(p_code);
begin
    return jsonb_build_object(
        'active', v_caller.id is not null,
        'min_app_version', (select min_app_version from base.settings),
        'model_versions', (select jsonb_agg(model_version) from base.model_versions)
    );
end $$;

-- Takes up to 50 records. The answer has one entry per record, in order:
--   {"status": "taken"}                       stored, or already here: not told which
--   {"status": "later",   "reason": "quota" | "full" | "model_version"}   keep it, try again
--   {"status": "refused", "reason": ...}      will never be taken
create function public.shared_contribute(p_code text, p_app_version text, p_records jsonb)
returns jsonb
language plpgsql security definer set search_path = ''
as $$
declare
    v_caller  base.contributors;
    v_limits  base.settings;
    v_count   bigint;
    v_record  jsonb;
    v_reason  text;
    v_results jsonb := '[]'::jsonb;
begin
    if jsonb_typeof(p_records) is distinct from 'array'
        or jsonb_array_length(p_records) > 50
        or pg_column_size(p_records) > 2000000
    then
        raise exception 'expected an array of at most 50 records' using errcode = '22023';
    end if;

    v_caller := base.contributor_for(p_code);
    if v_caller.id is null then
        raise exception 'not allowed' using errcode = '42501';
    end if;
    if v_caller.used_on <> current_date then
        v_caller.used_on := current_date;
        v_caller.used_today := 0;
    end if;

    perform base.expire_links();
    select * into v_limits from base.settings;
    select count(*) into v_count from base.records;

    for v_record in select value from jsonb_array_elements(p_records) loop
        if v_caller.used_today >= v_caller.daily_quota then
            v_results := v_results || '{"status": "later", "reason": "quota"}'::jsonb;
        elsif v_count >= v_limits.max_records then
            v_results := v_results || '{"status": "later", "reason": "full"}'::jsonb;
        elsif jsonb_typeof(v_record) = 'object' and not exists (
            select from base.model_versions m where m.model_version = v_record ->> 'model_version'
        ) then
            v_results := v_results || '{"status": "later", "reason": "model_version"}'::jsonb;
        else
            -- Charged before the outcome is known, so the quota does not tell
            -- a repeated record from a new one either.
            v_caller.used_today := v_caller.used_today + 1;
            v_count := v_count + 1;
            v_reason := case when jsonb_typeof(v_record) = 'object'
                then base.store_record(v_caller, p_app_version, v_record) else 'bad_value' end;
            v_results := v_results || case when v_reason is null
                then '{"status": "taken"}'::jsonb
                else jsonb_build_object('status', 'refused', 'reason', v_reason) end;
        end if;
    end loop;

    update base.contributors
    set used_on = v_caller.used_on, used_today = v_caller.used_today
    where id = v_caller.id;
    return v_results;
end $$;

-- "Delete what I sent and stop." Deletes the rows still linked to this code and
-- ends the code. Rows whose link has expired cannot be found any more.
create function public.shared_forget(p_code text) returns integer
language plpgsql security definer set search_path = ''
as $$
declare
    v_caller base.contributors := base.contributor_for(p_code);
begin
    if v_caller.role is distinct from 'friend' then
        raise exception 'not allowed' using errcode = '42501';
    end if;
    update base.contributors set revoked = true where id = v_caller.id;
    return base.delete_linked(v_caller.id);
end $$;


-- ------------------------------------------------------- the owner's calls --

-- The code is made on the owner's PC; only its hash comes here.
create function public.shared_invite(p_code text, p_new_code_hash text) returns bigint
language plpgsql security definer set search_path = ''
as $$
declare
    v_id bigint;
begin
    perform base.owner_for(p_code);
    if p_new_code_hash !~ '^[0-9a-f]{64}$' then
        raise exception 'expected a SHA-256 in hex' using errcode = '22023';
    end if;
    insert into base.contributors (code_hash, role, daily_quota)
    values (p_new_code_hash, 'friend', 600)
    returning id into v_id;
    return v_id;
end $$;

create function public.shared_revoke(p_code text, p_contributor bigint, p_delete_rows boolean)
returns integer
language plpgsql security definer set search_path = ''
as $$
begin
    perform base.owner_for(p_code);
    update base.contributors set revoked = true where id = p_contributor and role = 'friend';
    if not found then
        raise exception 'no such friend' using errcode = '22023';
    end if;
    return case when p_delete_rows then base.delete_linked(p_contributor) else 0 end;
end $$;

-- Rows after a given id, oldest first, for the owner's local copy. The links
-- are not in it: a copy must not outlive the base's own forgetting.
create function public.shared_pull(p_code text, p_after bigint, p_limit integer) returns jsonb
language plpgsql security definer set search_path = ''
as $$
begin
    perform base.owner_for(p_code);
    perform base.expire_links();
    return (
        select coalesce(jsonb_agg(jsonb_build_object(
            'id', r.id, 'track_key', r.track_key, 'title', r.title, 'artist', r.artist,
            'embedding', translate(encode(r.embedding, 'base64'), E'\n', ''),
            'fingerprint', translate(encode(r.fingerprint, 'base64'), E'\n', ''),
            'model_version', r.model_version, 'capture_source', r.capture_source,
            'window_start_s', r.window_start_s, 'window_len_s', r.window_len_s,
            'gain_mode', r.gain_mode, 'app_version', r.app_version
        ) order by r.id), '[]'::jsonb)
        from (
            select * from base.records where id > p_after order by id
            limit least(greatest(p_limit, 1), 200)
        ) r
    );
end $$;

create function public.shared_deletions(p_code text, p_after bigint) returns jsonb
language plpgsql security definer set search_path = ''
as $$
begin
    perform base.owner_for(p_code);
    return (
        select coalesce(jsonb_agg(jsonb_build_object('seq', d.seq, 'record_id', d.record_id)
            order by d.seq), '[]'::jsonb)
        from (select * from base.deletions where seq > p_after order by seq limit 5000) d
    );
end $$;

create function public.shared_stats(p_code text) returns jsonb
language plpgsql security definer set search_path = ''
as $$
begin
    perform base.owner_for(p_code);
    return jsonb_build_object(
        'records', (select count(*) from base.records),
        'max_records', (select max_records from base.settings),
        'database_mb', pg_database_size(current_database()) / 1000000,
        'contributors', (
            select coalesce(jsonb_agg(jsonb_build_object(
                'id', c.id, 'role', c.role, 'revoked', c.revoked,
                'linked_records', (select count(*) from base.links l where l.contributor_id = c.id)
            ) order by c.id), '[]'::jsonb)
            from base.contributors c
        )
    );
end $$;


-- ------------------------------------------------------------ who may call --

-- Functions are callable by everyone unless told otherwise.
revoke execute on all functions in schema base from public;
revoke execute on all functions in schema public from public;
grant execute on function
    public.shared_hello(text),
    public.shared_contribute(text, text, jsonb),
    public.shared_forget(text),
    public.shared_invite(text, text),
    public.shared_revoke(text, bigint, boolean),
    public.shared_pull(text, bigint, integer),
    public.shared_deletions(text, bigint),
    public.shared_stats(text)
to anon;


-- --------------------------------------------------------- the first code --

-- 26 characters of base32, 128 random bits: nothing to guess.
with fresh as (
    select string_agg(substr('abcdefghijklmnopqrstuvwxyz234567',
        1 + get_byte(uuid_send(gen_random_uuid()), 0) % 32, 1), '') as code
    from generate_series(1, 26)
), stored as (
    insert into base.contributors (code_hash, role, daily_quota)
    select base.hash_code(code), 'owner', 20000 from fresh
)
select code as owner_code_shown_once from fresh;
