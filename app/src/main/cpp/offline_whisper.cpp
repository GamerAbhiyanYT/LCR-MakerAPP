#include <jni.h>
#include <string>
#include <algorithm>
#include <atomic>
#include <thread>
#include <cstdio>
#include <cstdarg>
#include <ctime>
#include <cctype>
#include <chrono>
#include <sys/stat.h>
#include <sys/resource.h>
#include <android/log.h>
#include "whisper.h"
#include "ggml-backend.h"

// One transcription runs at a time (guarded in Java). Each line is flushed so it survives a crash or kill.
static FILE *g_log = nullptr;
static void diag(const char *fmt, ...) {
    char line[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(line, sizeof(line), fmt, args);
    va_end(args);
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "%s", line);
    if (g_log) {
        char ts[16];
        const time_t now = time(nullptr);
        struct tm tm_now {};
        localtime_r(&now, &tm_now);
        strftime(ts, sizeof(ts), "%H:%M:%S", &tm_now);
        fprintf(g_log, "%s native: %s\n", ts, line);
        fflush(g_log);
    }
}
static void whisper_log(enum ggml_log_level, const char *text, void *) {
    std::string line(text ? text : "");
    while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
    if (!line.empty()) diag("%s", line.c_str());
}
static std::string escape_json(const char *s) {
    std::string out;
    for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; ++p) {
        switch (*p) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: if (*p >= 0x20) out += (char)*p;
        }
    }
    return out;
}

// "*music*", "[Music]", "(applause)" and bare note symbols describe sound; they are not lyrics.
static bool is_sound_label(const char *text) {
    std::string s(text ? text : "");
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return true;
    s = s.substr(first, s.find_last_not_of(" \t\r\n") - first + 1);
    if ((s.front() == '*' && s.back() == '*') || (s.front() == '[' && s.back() == ']') ||
        (s.front() == '(' && s.back() == ')')) return true;
    for (size_t i = 0; i < s.size(); ) {
        if (s.compare(i, 3, "\u266a") == 0 || s.compare(i, 3, "\u266b") == 0) i += 3;
        else if (s[i] == ' ') i += 1;
        else return false;
    }
    return true;
}

// Segment t0 is a coarse guess (often a whole second, and it can include the silence before the
// line). The DTW time of the first spoken token is where the line is actually heard.
static int64_t line_start(struct whisper_context *ctx, int i) {
    const int count = whisper_full_n_tokens(ctx, i);
    for (int j = 0; j < count; ++j) {
        const whisper_token_data token = whisper_full_get_token_data(ctx, i, j);
        if (token.id >= whisper_token_eot(ctx) || token.t_dtw < 0) continue;
        for (const unsigned char *c = (const unsigned char *) whisper_full_get_token_text(ctx, i, j); c && *c; ++c) {
            if (*c >= 0x80 || isalnum(*c)) return token.t_dtw;
        }
    }
    return whisper_full_get_segment_t0(ctx, i);
}

// Where the singing of a segment ends. Without DTW this is Whisper's own, looser, end time.
static int64_t line_end(struct whisper_context *ctx, int i) {
    for (int j = whisper_full_n_tokens(ctx, i) - 1; j >= 0; --j) {
        const whisper_token_data token = whisper_full_get_token_data(ctx, i, j);
        if (token.id >= whisper_token_eot(ctx) || token.t_dtw < 0) continue;
        return token.t_dtw + 100;  // t_dtw marks where the last word begins
    }
    return whisper_full_get_segment_t1(ctx, i);
}

static std::string line_json(int64_t t, const char *text) {
    return "{\"start\":" + std::to_string(t / 100.0) + ",\"text\":\"" + escape_json(text) + "\"}";
}

static std::atomic<bool> g_cancel{false};
static bool on_abort(void *) { return g_cancel.load(); }

// How much of the phone Whisper may take. Fewer threads and a lower priority keep the screen responsive.
static std::atomic<int> g_threads{4};
static std::atomic<int> g_nice{5};

extern "C" JNIEXPORT void JNICALL
Java_com_abhiyan_lrcmaker_OfflineWhisper_setLoadNative(JNIEnv *, jclass, jint threads, jint nice_value) {
    g_threads.store(threads);
    g_nice.store(nice_value);
}

extern "C" JNIEXPORT void JNICALL
Java_com_abhiyan_lrcmaker_OfflineWhisper_setCancelNative(JNIEnv *, jclass, jboolean cancel) {
    g_cancel.store(cancel);
}

static bool on_encoder_begin(struct whisper_context *, struct whisper_state *, void *) {
    diag("encoder: mulai jendela audio");
    return true;
}
static void on_logits(struct whisper_context *, struct whisper_state *, const whisper_token_data *,
                      int n_tokens, float *, void *) {
    if (n_tokens == 0) diag("decoder: percobaan decode baru");
    else if (n_tokens % 50 == 0) diag("decoder: %d token", n_tokens);
}
struct ProgressBridge {
    JNIEnv *env;
    jobject listener;
    jmethodID method;
    jmethodID line;
    int last;
};

// Sends each recognised line to the screen as soon as its 30 second window is finished.
static void on_segment(struct whisper_context *ctx, struct whisper_state *, int n_new, void *user_data) {
    const int total = whisper_full_n_segments(ctx);
    diag("decoder: +%d segmen, total %d", n_new, total);
    ProgressBridge *bridge = static_cast<ProgressBridge *>(user_data);
    if (!bridge || !bridge->listener || !bridge->line) return;
    for (int i = std::max(0, total - n_new); i < total; ++i) {
        const char *txt = whisper_full_get_segment_text(ctx, i);
        if (is_sound_label(txt)) continue;
        const std::string json = line_json(line_start(ctx, i), txt);
        jbyteArray bytes = bridge->env->NewByteArray((jsize) json.size());
        if (!bytes) return;
        bridge->env->SetByteArrayRegion(bytes, 0, (jsize) json.size(), reinterpret_cast<const jbyte *>(json.data()));
        bridge->env->CallVoidMethod(bridge->listener, bridge->line, bytes);
        bridge->env->DeleteLocalRef(bytes);
        if (bridge->env->ExceptionCheck()) bridge->env->ExceptionClear();
    }
}
static void whisper_progress(struct whisper_context *, struct whisper_state *, int progress, void * user_data) {
    ProgressBridge *bridge = static_cast<ProgressBridge *>(user_data);
    if (!bridge || !bridge->listener || !bridge->method) return;
    int mapped = 15 + (std::min(progress, 100) * 85 / 100);
    if (mapped < bridge->last) mapped = bridge->last;
    if (mapped == bridge->last) { diag("progress whisper=%d%%", progress); return; }
    diag("progress whisper=%d%%", progress);
    bridge->last = mapped;
    jstring stage = bridge->env->NewStringUTF("Mengenali suara");
    bridge->env->CallVoidMethod(bridge->listener, bridge->method, mapped, stage);
    bridge->env->DeleteLocalRef(stage);
    if (bridge->env->ExceptionCheck()) bridge->env->ExceptionClear();
}

// NewStringUTF expects Modified UTF-8 and aborts on emoji or split characters from Whisper,
// so results go back as raw bytes and Java decodes them.
static jbyteArray to_bytes(JNIEnv *env, const std::string &s) {
    jbyteArray out = env->NewByteArray((jsize) s.size());
    if (out) env->SetByteArrayRegion(out, 0, (jsize) s.size(), reinterpret_cast<const jbyte *>(s.data()));
    return out;
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_abhiyan_lrcmaker_OfflineWhisper_transcribeNative(
        JNIEnv *env, jclass, jstring model_path, jfloatArray audio, jstring language, jstring mode, jobject listener, jstring log_path,
        jstring lib_dir, jboolean precise_time) {
    const char *log_file = env->GetStringUTFChars(log_path, nullptr);
    g_log = log_file ? fopen(log_file, "a") : nullptr;
    if (log_file) env->ReleaseStringUTFChars(log_path, log_file);
    whisper_log_set(whisper_log, nullptr);
    if (ggml_backend_dev_count() == 0) {
        const char *dir = env->GetStringUTFChars(lib_dir, nullptr);
        if (dir) {
            ggml_backend_load_all_from_path(dir);
            env->ReleaseStringUTFChars(lib_dir, dir);
        }
    }
    if (ggml_backend_dev_count() == 0) {
        diag("error: engine CPU tidak bisa dimuat");
        if (g_log) fclose(g_log);
        g_log = nullptr;
        return to_bytes(env, "{\"error\":\"Engine CPU tidak bisa dimuat\"}");
    }
#ifdef __OPTIMIZE__
    diag("build native: dioptimasi");
#else
    diag("build native: TANPA optimasi (-O0)");
#endif
    const char *path = env->GetStringUTFChars(model_path, nullptr);
    const char *lang = language ? env->GetStringUTFChars(language, nullptr) : nullptr;
    const char *mode_text = mode ? env->GetStringUTFChars(mode, nullptr) : nullptr;
    jsize n = env->GetArrayLength(audio);
    jfloat *samples = env->GetFloatArrayElements(audio, nullptr);
    if (!path || !samples || n <= 0) {
        if (path) env->ReleaseStringUTFChars(model_path, path);
        if (lang) env->ReleaseStringUTFChars(language, lang);
        if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
        { diag("error: %s", "{\"error\":\"Audio kosong atau model tidak tersedia\"}"); if (g_log) fclose(g_log); g_log = nullptr; return to_bytes(env, "{\"error\":\"Audio kosong atau model tidak tersedia\"}"); }
    }

    struct stat model_stat {};
    if (stat(path, &model_stat) != 0 || model_stat.st_size <= 0) {
        __android_log_print(ANDROID_LOG_ERROR, "LRCWhisper", "Model file missing/unreadable: %s", path);
        env->ReleaseFloatArrayElements(audio, samples, JNI_ABORT);
        env->ReleaseStringUTFChars(model_path, path);
        if (lang) env->ReleaseStringUTFChars(language, lang);
        if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
        { diag("error: %s", "{\"error\":\"File model tidak ditemukan atau tidak bisa dibaca. Periksa unduhan model Turbo.\"}"); if (g_log) fclose(g_log); g_log = nullptr; return to_bytes(env, "{\"error\":\"File model tidak ditemukan atau tidak bisa dibaca. Periksa unduhan model Turbo.\"}"); }
    }
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "Loading model: %s (%lld bytes)", path, (long long) model_stat.st_size);
    FILE *probe = fopen(path, "rb");
    char magic[4] = {0, 0, 0, 0};
    size_t magic_read = probe ? fread(magic, 1, sizeof(magic), probe) : 0;
    if (probe) fclose(probe);
    __android_log_print(ANDROID_LOG_INFO, "LRCWhisper", "Model header bytes read: %zu", magic_read);

    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    // Word-level alignment for line timestamps. whisper.cpp cannot combine it with flash attention.
    // Precise times cost speed. The recognised text comes from the same model either way.
    cp.flash_attn = !precise_time;
    cp.dtw_token_timestamps = precise_time;
    cp.dtw_aheads_preset = std::string(path).find("large-v3-turbo") != std::string::npos
        ? WHISPER_AHEADS_LARGE_V3_TURBO : WHISPER_AHEADS_BASE;
    whisper_context *ctx = whisper_init_from_file_with_params(path, cp);
    std::string result;
    if (!ctx) {
        __android_log_print(ANDROID_LOG_ERROR, "LRCWhisper", "whisper_init_from_file failed; file size=%lld, header=%02x %02x %02x %02x",
            (long long) model_stat.st_size, (unsigned char)magic[0], (unsigned char)magic[1], (unsigned char)magic[2], (unsigned char)magic[3]);
        result = "{\"error\":\"Model Turbo ditemukan tetapi gagal dimuat oleh engine. Restart aplikasi; jika tetap gagal, file model mungkin rusak atau RAM tidak cukup.\"}";
    } else {
        whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
        p.n_threads = std::max(2, std::min(g_threads.load(), (int) std::thread::hardware_concurrency()));
        // Applies to this worker thread; the threads Whisper starts from it inherit the value.
        if (setpriority(PRIO_PROCESS, 0, g_nice.load()) != 0) diag("prioritas thread tidak bisa diubah");
        diag("beban: thread=%d nice=%d", p.n_threads, g_nice.load());
        p.translate = false;
        // Feeding the previous window's text back in makes one bad line repeat for the rest of a song.
        p.no_context = true;
        p.print_progress = false;
        p.print_realtime = false;
        p.print_timestamps = false;
        p.print_special = false;
        p.suppress_blank = true;
        p.temperature = 0.0f;
        p.token_timestamps = false;
        ProgressBridge progress{env, listener, nullptr, nullptr, -1};
        if (listener) {
            jclass cls = env->GetObjectClass(listener);
            progress.method = env->GetMethodID(cls, "onProgress", "(ILjava/lang/String;)V");
            progress.line = env->GetMethodID(cls, "onLine", "([B)V");
            env->DeleteLocalRef(cls);
            p.progress_callback = whisper_progress;
            p.progress_callback_user_data = &progress;
        }
        p.language = (lang && std::string(lang) != "auto" && std::string(lang) != "") ? lang : "auto";
        if (listener && progress.method) {
            jstring stage = env->NewStringUTF("Mulai analisis AI");
            env->CallVoidMethod(listener, progress.method, 15, stage);
            env->DeleteLocalRef(stage);
            if (env->ExceptionCheck()) env->ExceptionClear();
        }
        p.encoder_begin_callback = on_encoder_begin;
        p.logits_filter_callback = on_logits;
        p.new_segment_callback = on_segment;
        p.new_segment_callback_user_data = &progress;
        p.abort_callback = on_abort;
        diag("whisper_full mulai: samples=%d (%.1f dtk) thread=%d core=%u bahasa=%s",
             (int) n, n / 16000.0, p.n_threads, std::thread::hardware_concurrency(), p.language);
        diag("%s", whisper_print_system_info());
        const auto started = std::chrono::steady_clock::now();
        const int rc = whisper_full(ctx, p, samples, n);
        diag("whisper_full selesai: rc=%d, %.1f dtk, segmen=%d", rc,
             std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
             whisper_full_n_segments(ctx));
        whisper_print_timings(ctx);
        if (g_cancel.load()) {
            result = "{\"error\":\"Proses dibatalkan\"}";
        } else if (rc != 0) {
            result = "{\"error\":\"Transkripsi gagal diproses\"}";
        } else {
            const int count = whisper_full_n_segments(ctx);
            // A long stretch without words is shown as notes until the next line starts.
            const int64_t audio_end = (int64_t) n / 160;
            const char *notes = "\u266a\u266a\u266a";
            result = "{\"segments\":[";
            int64_t previous = 0, sung_until = 0;
            bool first_line = true;
            auto add = [&](int64_t t, const char *text) {
                if (!first_line) result += ",";
                first_line = false;
                result += line_json(t, text);
            };
            for (int i = 0; i < count; ++i) {
                const char *txt = whisper_full_get_segment_text(ctx, i);
                if (is_sound_label(txt)) continue;
                const int64_t t = std::max(previous, line_start(ctx, i));
                previous = t;
                if (first_line && t >= 500) add(0, notes);
                else if (!first_line && t - sung_until >= 800) add(sung_until, notes);
                diag("baris %d: t0=%.2f mulai=%.2f akhir=%.2f", i, whisper_full_get_segment_t0(ctx, i) / 100.0,
                     t / 100.0, line_end(ctx, i) / 100.0);
                add(t, txt);
                sung_until = std::max(t, line_end(ctx, i));
            }
            if (!first_line && audio_end - sung_until >= 800) add(sung_until, notes);
            result += "]}";
        }
        whisper_free(ctx);
    }
    env->ReleaseFloatArrayElements(audio, samples, JNI_ABORT);
    env->ReleaseStringUTFChars(model_path, path);
    if (lang) env->ReleaseStringUTFChars(language, lang);
    if (mode_text) env->ReleaseStringUTFChars(mode, mode_text);
    if (g_log) fclose(g_log);
    g_log = nullptr;
    return to_bytes(env, result);
}
