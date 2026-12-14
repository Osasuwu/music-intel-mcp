// wasapi_loopback_helper.exe — minimal native WASAPI per-process loopback
// capture (issue #124). Activates VAD\Process_Loopback via
// ActivateAudioInterfaceAsync scoped to a target PID, then streams raw
// 16-bit PCM to stdout until max_seconds elapses or the process is killed.
//
// Exists because comtypes (Python) never receives the ActivateCompleted
// callback for this specific API — the callback is delivered by audiosrv
// via genuine out-of-process RPC, and a hand-rolled native repro proved
// that path works correctly outside comtypes. See PR description / issue
// #124 for the full debugging trail. This file is the proven-working
// min_repro.cpp extended with real IAudioCaptureClient capture, kept
// deliberately free of WIL/WRL/Media Foundation — a synchronous blocking
// loop on a single Win32 event is all a console helper needs.
//
// Wire protocol (stdout, binary):
//   1. One 16-byte header: struct { uint32 status; uint32 sampleRate;
//      uint32 channels; uint32 bitsPerSample; }. status == 0 means success
//      and sampleRate/channels/bitsPerSample describe every PCM byte that
//      follows. status != 0 is an HRESULT (or 0xFFFFFFFF for "activation
//      timed out") and no PCM follows — the process then exits non-zero.
//   2. On success: a continuous raw interleaved PCM byte stream (no further
//      framing) until max_seconds elapses or the process is terminated.
//
// Audio is never written to any file — stdout is the only sink (AC2).

#include <windows.h>
#include <audioclientactivationparams.h>
#include <mmdeviceapi.h>
#include <audioclient.h>
#include <mmreg.h>
#include <ksmedia.h>
#include <objbase.h>
#include <io.h>
#include <fcntl.h>
#include <cstdio>
#include <cstdint>
#include <atomic>
#include <vector>

namespace {

class Handler : public IActivateAudioInterfaceCompletionHandler {
public:
    Handler() { hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr); }
    ~Handler() {
        if (hEvent) CloseHandle(hEvent);
        if (audioClient) audioClient->Release();
    }

    // IUnknown
    HRESULT STDMETHODCALLTYPE QueryInterface(REFIID riid, void** ppv) override {
        if (riid == __uuidof(IUnknown) ||
            riid == __uuidof(IActivateAudioInterfaceCompletionHandler) ||
            riid == __uuidof(IAgileObject)) {
            *ppv = static_cast<IActivateAudioInterfaceCompletionHandler*>(this);
            AddRef();
            return S_OK;
        }
        *ppv = nullptr;
        return E_NOINTERFACE;
    }
    ULONG STDMETHODCALLTYPE AddRef() override { return ++refCount; }
    ULONG STDMETHODCALLTYPE Release() override {
        ULONG r = --refCount;
        if (r == 0) delete this;
        return r;
    }

    // IActivateAudioInterfaceCompletionHandler — delivered on an MTA worker
    // thread by audiosrv via out-of-process RPC. No message pump needed:
    // the caller blocks on hEvent with WaitForSingleObject.
    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* operation) override {
        HRESULT hrActivate = E_UNEXPECTED;
        IUnknown* punk = nullptr;
        operation->GetActivateResult(&hrActivate, &punk);
        activateResult = hrActivate;
        if (SUCCEEDED(hrActivate) && punk) {
            punk->QueryInterface(__uuidof(IAudioClient), reinterpret_cast<void**>(&audioClient));
        }
        if (punk) punk->Release();
        SetEvent(hEvent);
        return S_OK;
    }

    HANDLE hEvent = nullptr;
    HRESULT activateResult = E_UNEXPECTED;
    IAudioClient* audioClient = nullptr;
    std::atomic<ULONG> refCount{1};
};

void writeHeaderAndFlush(uint32_t status, uint32_t sampleRate, uint32_t channels, uint32_t bitsPerSample) {
    uint32_t header[4] = {status, sampleRate, channels, bitsPerSample};
    fwrite(header, sizeof(header), 1, stdout);
    fflush(stdout);
}

// Channel count of the default render endpoint's shared-mode mix format,
// or 0 if it cannot be read. Used by #298: on a multichannel endpoint
// (5.1/7.1) asking process loopback for stereo makes Windows downmix with
// normalised coefficients, which attenuates an ordinary stereo source by
// ~11.5 dB (measured 3.8x on a 7.1 headset endpoint). Capturing at the
// endpoint's own channel count and keeping FL/FR avoids that downmix.
UINT32 defaultRenderChannels(DWORD* channelMask) {
    *channelMask = 0;
    IMMDeviceEnumerator* enumerator = nullptr;
    HRESULT hr = CoCreateInstance(__uuidof(MMDeviceEnumerator), nullptr, CLSCTX_ALL,
                                  __uuidof(IMMDeviceEnumerator), reinterpret_cast<void**>(&enumerator));
    if (FAILED(hr) || !enumerator) return 0;
    IMMDevice* device = nullptr;
    hr = enumerator->GetDefaultAudioEndpoint(eRender, eConsole, &device);
    enumerator->Release();
    if (FAILED(hr) || !device) return 0;
    IAudioClient* client = nullptr;
    hr = device->Activate(__uuidof(IAudioClient), CLSCTX_ALL, nullptr, reinterpret_cast<void**>(&client));
    device->Release();
    if (FAILED(hr) || !client) return 0;
    WAVEFORMATEX* mix = nullptr;
    hr = client->GetMixFormat(&mix);
    client->Release();
    if (FAILED(hr) || !mix) return 0;
    UINT32 channels = mix->nChannels;
    if (mix->wFormatTag == WAVE_FORMAT_EXTENSIBLE && mix->cbSize >= 22) {
        *channelMask = reinterpret_cast<WAVEFORMATEXTENSIBLE*>(mix)->dwChannelMask;
    }
    CoTaskMemFree(mix);
    return channels;
}

int fail(uint32_t hr) {
    writeHeaderAndFlush(hr, 0, 0, 0);
    return 1;
}

}  // namespace

int wmain(int argc, wchar_t* argv[]) {
    if (argc < 3) {
        fwprintf(stderr, L"Usage: wasapi_loopback_helper.exe <pid> <max_seconds> [includetree|excludetree]\n");
        return 2;
    }
    DWORD targetPid = wcstoul(argv[1], nullptr, 0);
    double maxSeconds = _wtof(argv[2]);
    bool includeTree = true;
    if (argc >= 4 && wcscmp(argv[3], L"excludetree") == 0) {
        includeTree = false;
    }

    // stdout carries binary PCM — force binary mode so the CRT never
    // rewrites 0x0A bytes in the audio stream to 0x0D 0x0A.
    _setmode(_fileno(stdout), _O_BINARY);

    HRESULT hrInit = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    if (FAILED(hrInit) && hrInit != RPC_E_CHANGED_MODE) {
        return fail(static_cast<uint32_t>(hrInit));
    }

    AUDIOCLIENT_ACTIVATION_PARAMS activationParams = {};
    activationParams.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    activationParams.ProcessLoopbackParams.TargetProcessId = targetPid;
    activationParams.ProcessLoopbackParams.ProcessLoopbackMode = includeTree
        ? PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE
        : PROCESS_LOOPBACK_MODE_EXCLUDE_TARGET_PROCESS_TREE;

    PROPVARIANT activateParams = {};
    activateParams.vt = VT_BLOB;
    activateParams.blob.cbSize = sizeof(activationParams);
    activateParams.blob.pBlobData = reinterpret_cast<BYTE*>(&activationParams);

    Handler* handler = new Handler();
    IActivateAudioInterfaceAsyncOperation* asyncOp = nullptr;

    HRESULT hr = ActivateAudioInterfaceAsync(
        VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK,
        __uuidof(IAudioClient),
        &activateParams,
        handler,
        &asyncOp);
    if (FAILED(hr)) {
        int rc = fail(static_cast<uint32_t>(hr));
        handler->Release();
        return rc;
    }

    DWORD waitResult = WaitForSingleObject(handler->hEvent, 30000);
    if (waitResult != WAIT_OBJECT_0) {
        int rc = fail(0xFFFFFFFFu);  // sentinel: activation timed out
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }
    if (FAILED(handler->activateResult) || !handler->audioClient) {
        int rc = fail(static_cast<uint32_t>(handler->activateResult));
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }

    IAudioClient* audioClient = handler->audioClient;
    audioClient->AddRef();  // keep our own ref independent of handler's dtor

    // Output is always interleaved stereo 16-bit 44.1 kHz. The capture
    // format matches the endpoint's channel count when it is wider than
    // stereo (#298) — see defaultRenderChannels().
    const WORD outChannels = 2;
    DWORD endpointMask = 0;
    UINT32 endpointChannels = defaultRenderChannels(&endpointMask);
    WORD captureChannels = (endpointChannels > 2 && endpointChannels <= 16)
        ? static_cast<WORD>(endpointChannels) : outChannels;

    // Multichannel requests use WAVEFORMATEXTENSIBLE carrying the endpoint's
    // own speaker mask; plain stereo keeps the original WAVEFORMATEX.
    auto makeFormat = [endpointMask](WORD channels) {
        WAVEFORMATEXTENSIBLE f = {};
        f.Format.nChannels = channels;
        f.Format.nSamplesPerSec = 44100;
        f.Format.wBitsPerSample = 16;
        f.Format.nBlockAlign = static_cast<WORD>(channels * 16 / 8);
        f.Format.nAvgBytesPerSec = f.Format.nSamplesPerSec * f.Format.nBlockAlign;
        if (channels > 2) {
            f.Format.wFormatTag = WAVE_FORMAT_EXTENSIBLE;
            f.Format.cbSize = sizeof(WAVEFORMATEXTENSIBLE) - sizeof(WAVEFORMATEX);
            f.Samples.wValidBitsPerSample = 16;
            f.dwChannelMask = endpointMask;
            f.SubFormat = KSDATAFORMAT_SUBTYPE_PCM;
        } else {
            f.Format.wFormatTag = WAVE_FORMAT_PCM;
        }
        return f;
    };
    const DWORD streamFlags =
        AUDCLNT_STREAMFLAGS_LOOPBACK | AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM;

    WAVEFORMATEXTENSIBLE fmtx = makeFormat(captureChannels);
    hr = audioClient->Initialize(AUDCLNT_SHAREMODE_SHARED, streamFlags, 0, 0, &fmtx.Format, nullptr);
    if (FAILED(hr) && captureChannels != outChannels) {
        // Multichannel init refused: fall back to the plain stereo request
        // (attenuated on a multichannel endpoint, but capture still works).
        captureChannels = outChannels;
        fmtx = makeFormat(captureChannels);
        hr = audioClient->Initialize(AUDCLNT_SHAREMODE_SHARED, streamFlags, 0, 0, &fmtx.Format, nullptr);
    }
    const WAVEFORMATEX& format = fmtx.Format;
    if (FAILED(hr)) {
        int rc = fail(static_cast<uint32_t>(hr));
        audioClient->Release();
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }

    HANDLE sampleEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    hr = audioClient->SetEventHandle(sampleEvent);
    if (FAILED(hr)) {
        int rc = fail(static_cast<uint32_t>(hr));
        CloseHandle(sampleEvent);
        audioClient->Release();
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }

    IAudioCaptureClient* captureClient = nullptr;
    hr = audioClient->GetService(__uuidof(IAudioCaptureClient), reinterpret_cast<void**>(&captureClient));
    if (FAILED(hr)) {
        int rc = fail(static_cast<uint32_t>(hr));
        CloseHandle(sampleEvent);
        audioClient->Release();
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }

    hr = audioClient->Start();
    if (FAILED(hr)) {
        int rc = fail(static_cast<uint32_t>(hr));
        captureClient->Release();
        CloseHandle(sampleEvent);
        audioClient->Release();
        if (asyncOp) asyncOp->Release();
        handler->Release();
        return rc;
    }

    // Activation + Initialize + Start all succeeded — announce the format
    // and start streaming. Everything before this point is silent on stdout.
    writeHeaderAndFlush(0, format.nSamplesPerSec, outChannels, format.wBitsPerSample);

    std::vector<BYTE> zeros;
    std::vector<int16_t> stereo;
    ULONGLONG startTick = GetTickCount64();
    ULONGLONG maxMs = static_cast<ULONGLONG>(maxSeconds * 1000.0);

    while (GetTickCount64() - startTick < maxMs) {
        // 200ms poll period so the max-duration deadline is still honored
        // even if the stream goes quiet (e.g. target process pauses).
        DWORD w = WaitForSingleObject(sampleEvent, 200);
        if (w != WAIT_OBJECT_0) {
            continue;
        }

        UINT32 framesAvailable = 0;
        while (SUCCEEDED(captureClient->GetNextPacketSize(&framesAvailable)) && framesAvailable > 0) {
            BYTE* data = nullptr;
            DWORD flags = 0;
            hr = captureClient->GetBuffer(&data, &framesAvailable, &flags, nullptr, nullptr);
            if (FAILED(hr)) {
                break;
            }

            DWORD bytes = framesAvailable * outChannels * (format.wBitsPerSample / 8);
            if (flags & AUDCLNT_BUFFERFLAGS_SILENT) {
                // Silent packets aren't guaranteed a valid data pointer —
                // the client is expected to synthesize silence itself.
                if (zeros.size() < bytes) {
                    zeros.assign(bytes, 0);
                }
                fwrite(zeros.data(), 1, bytes, stdout);
            } else if (captureChannels == outChannels) {
                fwrite(data, 1, bytes, stdout);
            } else {
                // Keep FL/FR (the first two channels in WAVEFORMATEXTENSIBLE
                // order) of each multichannel frame.
                const int16_t* in = reinterpret_cast<const int16_t*>(data);
                stereo.resize(static_cast<size_t>(framesAvailable) * outChannels);
                for (UINT32 i = 0; i < framesAvailable; ++i) {
                    stereo[2 * i] = in[i * captureChannels];
                    stereo[2 * i + 1] = in[i * captureChannels + 1];
                }
                fwrite(stereo.data(), 1, bytes, stdout);
            }
            captureClient->ReleaseBuffer(framesAvailable);
        }
        fflush(stdout);
    }

    audioClient->Stop();
    captureClient->Release();
    CloseHandle(sampleEvent);
    audioClient->Release();
    if (asyncOp) asyncOp->Release();
    handler->Release();
    CoUninitialize();
    return 0;
}
