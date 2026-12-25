; Installer of the collector. Per user, no administrator rights, no pages to
; click through: it unpacks and starts the app, which asks its one question in
; its own window.
;
; The person's invite code travels in the file name,
; music-intel-setup_<code>.exe, so nothing has to be typed. A browser may add
; " (1)" to the name; only the 26 characters after the underscore are read.
; The code is handed to the app in %LOCALAPPDATA%\music-intel\invite-code.txt.

#ifndef AppVersion
  #error Build through packaging\build.ps1, which passes AppVersion
#endif

[Setup]
AppId={{5B0B9C0E-6F0D-4E0B-9C1B-0E0C7E0B7A51}
AppName=Music Intel Collector
AppVersion={#AppVersion}
AppPublisher=Osasuwu
AppPublisherURL=https://github.com/Osasuwu/music-intel-mcp
DefaultDirName={localappdata}\Programs\music-intel-collector
PrivilegesRequired=lowest
; Per-process loopback capture needs Windows 10 2004.
MinVersion=10.0.19041
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
DisableWelcomePage=yes
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
DisableFinishedPage=yes
UninstallDisplayIcon={app}\music-intel-collector.exe
UninstallDisplayName=Music Intel Collector
OutputDir=..\dist
OutputBaseFilename=music-intel-setup
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern

[Languages]
Name: "ru"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "en"; MessagesFile: "compiler:Default.isl"

[CustomMessages]
ru.DeleteData=Удалить и данные сборщика на этом компьютере (анализ треков, журнал, модель)?
en.DeleteData=Also delete the collector's data on this computer (track analyses, log, model)?

ru.Forget=Удалить из общей базы то, что отправлено с этого компьютера за последние 30 дней?
en.Forget=Delete from the shared base what this computer sent in the last 30 days?
ru.NotForgotten=Не получилось: база не ответила. Попроси удалить того, кто дал тебе эту программу.
en.NotForgotten=It did not work: the base did not answer. Ask the person who gave you this app.

[InstallDelete]
; An update must not leave modules of the previous version behind.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\music-intel-collector\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{userprograms}\Music Intel Collector"; Filename: "{app}\music-intel-collector.exe"

[Registry]
Root: HKCU; Subkey: "Software\Microsoft\Windows\CurrentVersion\Run"; ValueType: string; ValueName: "MusicIntelCollector"; ValueData: """{app}\music-intel-collector.exe"""; Flags: uninsdeletevalue

[Run]
Filename: "{app}\music-intel-collector.exe"; Flags: nowait skipifsilent

[Code]
const
  CodeLength = 26;

function DataHome: String;
begin
  Result := ExpandConstant('{localappdata}\music-intel');
end;

{ The first run of exactly 26 base32 characters that follows an underscore. }
function InviteCodeFromName(Name: String): String;
var
  I, J: Integer;
  C: String;
begin
  Result := '';
  Name := Lowercase(Name);
  for I := 1 to Length(Name) - CodeLength do
    if (Name[I] = '_') and (Result = '') then
    begin
      C := Copy(Name, I + 1, CodeLength);
      for J := 1 to CodeLength do
        if Pos(C[J], 'abcdefghijklmnopqrstuvwxyz234567') = 0 then
        begin
          C := '';
          break;
        end;
      Result := C;
    end;
end;

procedure StopRunningApp;
var
  ResultCode: Integer;
begin
  Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM music-intel-collector.exe', '',
    SW_HIDE, ewWaitUntilTerminated, ResultCode);
end;

function PrepareToInstall(var NeedsRestart: Boolean): String;
begin
  StopRunningApp;
  Result := '';
end;

procedure CurStepChanged(CurStep: TSetupStep);
var
  Code: String;
begin
  if CurStep <> ssPostInstall then
    exit;
  Code := InviteCodeFromName(ExtractFileName(ExpandConstant('{srcexe}')));
  if Code <> '' then
  begin
    ForceDirectories(DataHome);
    SaveStringToFile(DataHome + '\invite-code.txt', Code, False);
  end;
end;

procedure OfferToForget;
var
  ResultCode: Integer;
begin
  if not FileExists(DataHome + '\invite-code.txt') then
    exit;
  if SuppressibleMsgBox(CustomMessage('Forget'), mbConfirmation, MB_YESNO, IDNO) <> IDYES then
    exit;
  if not Exec(ExpandConstant('{app}\music-intel-collector.exe'), '--forget', '', SW_HIDE,
    ewWaitUntilTerminated, ResultCode) or (ResultCode <> 0) then
    SuppressibleMsgBox(CustomMessage('NotForgotten'), mbError, MB_OK, IDOK);
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then
  begin
    StopRunningApp;
    OfferToForget;
  end;
  if (CurUninstallStep = usPostUninstall) and DirExists(DataHome) then
    if SuppressibleMsgBox(CustomMessage('DeleteData'), mbConfirmation, MB_YESNO, IDNO) = IDYES then
      DelTree(DataHome, True, True, True);
end;
