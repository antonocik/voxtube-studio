# VoxTube Studio — Studio Dubbing Bilingual YouTube (VoxCPM)

> **EN —** VoxTube Studio turns any YouTube video (or your own upload) into a **bilingual dubbed video**: it reads the transcript, translates it, re-voices every segment with **VoxCPM2 zero-shot voice cloning**, time-fits the audio to the original timeline, and ships a video with **two audio tracks + bilingual subtitles**. Web UI, CLI and REST API included.

Studio dubbing dua bahasa untuk YouTube, dibangun di atas [VoxCPM](https://github.com/OpenBMB/VoxCPM) (VoxCPM2, 2B, 30 bahasa, cloning nol-contoh, audio 48 kHz).

Tempel tautan YouTube → dapatkan video dengan **dua trek audio** (dubbing + asli), **subtitle bilingual**, dan **transkrip sejajar** — tanpa perlu menyentuh editor video.

```
 YouTube / file / URL
        │
        ▼
   ┌─────────┐   ┌──────────┐   ┌───────────┐   ┌──────────┐   ┌──────────────┐
   │ ingest  │──▶│transcript│──▶│ translate │──▶│  voices  │──▶│ VoxCPM2 TTS  │
   │ yt-dlp  │   │ captions │   │ LLM/Google│   │ ref clips│   │ clone/orig   │
   └─────────┘   │ whisper  │   └───────────┘   └──────────┘   └──────┬───────┘
                 └──────────┘                                          │
        ┌──────────────────────────────────────────────────────────────┘
        ▼
   ┌────────────┐   ┌───────────┐   ┌──────────────┐
   │  time-fit  │──▶│ subtitles │──▶│     mux      │──▶ dubbed.mp4 (dub + original)
   │ atempo/mix │   │ srt/vtt   │   │ ffmpeg 2 ack │──▶ subtitles.bilingual.srt/.vtt
   └────────────┘   └───────────┘   └──────────────┘──▶ dubbed.wav / dubbed.m4a
```

![Dubbing deck](docs/screenshot-deck.webp)

![Job detail: A/B preview, stage rail, live log, downloads](docs/screenshot-job.webp)

## Fitur

- **Masukan fleksibel** — tautan YouTube (yt-dlp), URL media langsung, unggahan video/audio, atau path lokal. Subtitle `.srt`/`.vtt` di sebelah berkas otomatis dipakai.
- **Transkrip berlapis** — subtitle manual YouTube → auto-caption (dibersihkan dari duplikasi *rolling*) → sidecar → [faster-whisper](https://github.com/SYSTRAN/faster-whisper) bila tidak ada caption.
- **Terjemahan bertingkat** — endpoint LLM OpenAI-compatible (konteks antar-baris, output JSON ketat) → endpoint Google publik (tanpa kunci) → identitas. Dibatasi per batch agar segmen tetap sejajar.
- **Kloning suara VoxCPM2** — setiap segmen memakai potongan audio asli pada rentang waktu yang sama sebagai referensi, sehingga timbre pembicara terbawa ke bahasa target. Tersedia juga mode *voice design* (suara baru dari deskripsi) dan *suara saya* (unggah 3–10 detik referensi).
- **Time-fit otomatis** — klip yang kepanjangan dipercepat (hingga `VOXTUBE_MAX_SPEED`), yang terlalu pendek diperlambat ringan, lalu diletakkan tepat pada timeline dengan fade 20 ms; sisa audio di celah tetap kosong agar tidak menabrak segmen berikutnya.
- **Keluaran bilingual** — MP4 dengan trek audio dubbing (default) + trek asli, subtitle bilingual tertanam (soft subs), `subtitles.bilingual.srt/.vtt`, SRT per bahasa, `dubbed.wav`, `manifest.json`.
- **Ubah suara (voice changer)** — setelah job selesai, trek dubbing bisa diubah nadanya tanpa sintesis ulang: 6 preset (`neutral`, `deep`, `female`, `child`, `warm`, `bright`), geser pitch −12…+12 semitone, plus EQ bass/treble. Memakai `rubberband` (formant dipertahankan) bila ffmpeg mendukungnya, jika tidak jatuh ke `asetrate`+`atempo`. Ada tombol *Dengar cuplikan* (6 detik) sebelum render ulang; hasilnya job baru yang memakai ulang transkrip, subtitle, dan video asli.
- **Pratinjau A/B** di UI: tombol *Dubbing* / *Asli* untuk membandingkan hasil.
- **UI dua bahasa** (Indonesia/English), progres per tahap, log pipeline langsung (SSE), unduhan per artefak.
- **CLI & REST API** untuk otomasi/batch.
- **Degradasi anggun** — tanpa GPU atau tanpa model, mesin `demo` tetap menjalankan seluruh pipeline (audio placeholder) sehingga UI, timing, dan mux bisa diuji; caption YouTube yang ditolak/terbatas tidak menggagalkan job (fallback ke faster-whisper), dan bahasa sumber = target otomatis melewati tahap terjemahan.

## Instalasi

Butuh **Python ≥ 3.10** (disarankan 3.12) dan **ffmpeg**.

```bash
# 1. dependensi sistem
sudo apt-get update && sudo apt-get install -y ffmpeg

# 2. lingkungan Python
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt          # API, yt-dlp, audio

# 3. mesin TTS VoxCPM (opsional tapi disarankan)
uv pip install --torch-backend=cpu -r requirements-tts.txt   # CPU
# atau, untuk GPU CUDA:
# uv pip install -r requirements-tts.txt

# 4. transkrip untuk video tanpa caption (opsional)
uv pip install "faster-whisper>=1.0"
```

Untuk YouTube yang makin sering meminta *JS challenge*, pasang [Deno](https://deno.com/) di `PATH`
dan aktifkan solver resmi yt-dlp:

```bash
export VOXTUBE_YTDLP_REMOTE_COMPONENTS=ejs:github   # unduh solver EJS resmi yt-dlp
```

Video yang tetap menolak (usia/region/bot check) bisa memakai `VOXTUBE_YTDLP_COOKIES` atau unggahan sendiri.

> Model `openbmb/VoxCPM2` (~5 GB) diunduh otomatis pada sintesis pertama.
> Untuk produksi berlatensi rendah gunakan vLLM-Omni / Nano-vLLM-VoxCPM dan set `VOXTUBE_TTS_BACKEND=http`.

Konfigurasi lewat variabel lingkungan — salin `.env.example` menjadi `.env` atau ekspor langsung:

```bash
export VOXTUBE_TTS_BACKEND=auto          # auto | voxcpm | http | demo
export VOXTUBE_VOXCPM_DEVICE=auto        # auto | cpu | cuda | cuda:0 | mps
export VOXTUBE_TRANSLATOR=auto           # auto | llm | google | identity
export VOXTUBE_LLM_BASE_URL=https://api.openai.com/v1
export VOXTUBE_LLM_API_KEY=sk-...        # opsional, kualitas terjemahan terbaik
export VOXTUBE_LLM_MODEL=gpt-4o-mini
export VOXTUBE_ASR=auto                  # auto | youtube | whisper | sidecar
export VOXTUBE_WHISPER_MODEL=small       # tiny | base | small | medium | large-v3
```

### Docker

```bash
docker build -t voxtube .        # CPU wheel; pakai --build-arg TORCH_INDEX=...cu124 untuk CUDA
docker run --rm -p 8000:8000 -v $PWD/data:/data -v $PWD/models:/models voxtube
```

## Menjalankan

```bash
# Web UI + API  →  http://localhost:8000
uvicorn app.main:app --host 0.0.0.0 --port 8000

# CLI: satu video langsung jadi
python -m app.cli dub "https://www.youtube.com/watch?v=XXXXXXXXXXX" --to id --from en

# pilih mode suara & simpan hasil ke folder lain
python -m app.cli dub ./rekaman.mp4 --to en --voice design \
    --desc "pria muda, hangat, tempo santai" --out ./hasil

# ubah suara hasil dubbing: preset + geser pitch (semitone)
python -m app.cli dub ./rekaman.mp4 --to id --voice-preset deep --pitch -2

# paksa mesin transkrip/terjemahan tertentu, batasi percepatan audio
python -m app.cli dub ./rekaman.mp4 --to id --asr whisper --translator google --max-speed 1.25

# mesin apa yang terdeteksi di mesin ini?
python -m app.cli capabilities
python -m app.cli jobs
```

## REST API

| Metode | Endpoint | Keterangan |
| --- | --- | --- |
| `GET` | `/api/health` | status server |
| `GET` | `/api/capabilities` | mesin TTS/translator/ASR yang tersedia, 30 bahasa, catatan lingkungan |
| `POST` | `/api/uploads` | multipart `file`, `kind=media\|subtitle\|reference`, `group` untuk menggabungkan media + subtitle |
| `POST` | `/api/jobs` | buat pekerjaan dubbing (`source`, `source_lang`, `target_lang`, `options`) |
| `GET` | `/api/jobs` | daftar pekerjaan terakhir |
| `GET` | `/api/jobs/{id}` | detail + progres + log + hasil |
| `GET` | `/api/jobs/{id}/events` | SSE progres & log real-time |
| `POST` | `/api/jobs/{id}/cancel` | batalkan |
| `DELETE` | `/api/jobs/{id}` | hapus pekerjaan + berkasnya |
| `GET` | `/api/jobs/{id}/files/{name}` | unduh artefak (dibatasi ke folder job) |
| `POST` | `/api/jobs/{id}/revoice` | ubah suara job yang sudah selesai → job baru (`preset`, `pitch_semitones`, `bass_db`, `treble_db`, `formant_preserved`) |
| `POST` | `/api/jobs/{id}/voice-preview` | cuplikan 6 detik dari trek dubbing dengan suara baru (WAV) |
| `GET` | `/api/voice-presets` | daftar preset ubah suara beserta nilai pitch/bass/treble |
| `POST` | `/api/preview/translate` | uji terjemahan satu kalimat |
| `POST` | `/api/preview/voice-change` | ubah suara berkas apa pun (multipart `file` atau `upload_id`) → WAV |
| `POST` | `/api/preview/tts` | uji suara (WAV), termasuk *voice design* |

Contoh:

```bash
curl -X POST localhost:8000/api/jobs -H 'content-type: application/json' -d '{
  "source": "https://www.youtube.com/watch?v=XXXXXXXXXXX",
  "source_lang": "auto",
  "target_lang": "id",
  "options": {"voice_mode": "clone", "mix_original_gain": 0.12}
}'
```

Opsi pekerjaan: `voice_mode` (`clone`/`design`/`upload`), `voice_description`, `reference_upload_id`,
`cfg_value`, `inference_timesteps`, `max_speed`, `mix_original_gain` (0–0.5, bed audio asli),
`bilingual_subtitles`, `translator`, `asr`, `tts_backend`, `max_duration`, `voice_change`.

Ubah suara bisa diminta sejak awal (`options.voice_change`) atau menyusul lewat `/revoice`:

```bash
# 1. dubbing biasa
curl -X POST localhost:8000/api/jobs -H 'content-type: application/json' \
  -d '{"source":"https://youtu.be/XXXXXXXXXXX","target_lang":"id"}'

# 2. setelah job selesai, render ulang dengan suara lebih berat
curl -X POST localhost:8000/api/jobs/<job-id>/revoice -H 'content-type: application/json' \
  -d '{"preset":"deep","pitch_semitones":-3}'
```

`voice_change` menerima `preset` (nama preset) dan `pitch_semitones`/`bass_db`/`treble_db`
(bila diisi, menimpa nilai preset) serta `formant_preserved` (default `true`).

## Konfigurasi utama

| Variabel | Default | Fungsi |
| --- | --- | --- |
| `VOXTUBE_DATA_DIR` | `./data` | lokasi SQLite, unggahan, dan artefak job |
| `VOXTUBE_MAX_JOBS` | `1` | worker paralel (biarkan 1 di GPU tunggal) |
| `VOXTUBE_MAX_DURATION` | `3600` | batas durasi video (detik) |
| `VOXTUBE_TTS_BACKEND` | `auto` | `voxcpm` lokal, `http` (vLLM-Omni), atau `demo` |
| `VOXTUBE_VOXCPM_MODEL` | `openbmb/VoxCPM2` | id HF atau path lokal |
| `VOXTUBE_VOXCPM_CFG` / `_TIMESTEPS` | `2.0` / `10` | kualitas vs kecepatan |
| `VOXTUBE_VOICE_MODE` | `clone` | mode suara default |
| `VOXTUBE_TORCH_THREADS` | `8` | thread CPU untuk inferensi |
| `VOXTUBE_TTS_HTTP_BASE` / `_KEY` / `_MODEL` | – | server `/v1/audio/speech` OpenAI-compatible |
| `VOXTUBE_TRANSLATOR` | `auto` | `llm`, `google`, `identity` |
| `VOXTUBE_LLM_*` | – | endpoint chat OpenAI-compatible |
| `VOXTUBE_ASR` | `auto` | `youtube`, `whisper`, `sidecar` |
| `VOXTUBE_YTDLP_COOKIES` | – | berkas cookies untuk video terbatas |
| `VOXTUBE_YTDLP_REMOTE_COMPONENTS` | – | mis. `ejs:github` untuk solver JS challenge YouTube |
| `VOXTUBE_ALLOW_LOCAL_SOURCES` | `1` | izinkan path lokal sebagai `source`; set `0` pada server publik |
| `VOXTUBE_VIDEO_MAX_HEIGHT` | `1080` | batas tinggi saat video harus di-transcode |

## Cara kerja

1. **Ingest** — yt-dlp mengunduh media lebih dulu, lalu caption diunduh terpisah (kegagalan caption tidak mematikan job); audio diekstrak ke 16 kHz (ASR) dan 24 kHz (referensi suara).
2. **Transkrip** — caption diparse (SRT/VTT), tag `<c>`/`<00:00:01>` dibuang, duplikasi auto-caption digabung, baris non-ucapan (`[Music]`, `♪`) dibuang.
3. **Segmentasi** — cue digabung menjadi segmen yang bisa diucapkan (≤ 180 karakter, ≤ 9 detik, jeda ≤ 1,2 detik); cue panjang dipecah dengan alokasi waktu proporsional.
4. **Terjemahan** — per batch 20 segmen dengan konteks dua baris sebelumnya; JSON divalidasi, kegagalan di-fallback ke provider berikutnya.
5. **Referensi suara** — per segmen diambil jendela 3–8 detik dari audio asli (highpass + loudnorm), dengan fallback referensi global.
6. **Sintesis** — VoxCPM2 `generate(text, reference_wav_path=...)`; `sample_rate` mengikuti model (48 kHz untuk VoxCPM2).
7. **Time-fit** — `atempo` ≤ 1,35× (atau perlambatan ≥ 0,82×), lalu penempatan pada timeline dengan fade dan pembatasan tumpang tindih.
8. **Mux** — `ffmpeg` menyusun MP4: video (copy bila H.264/HEVC/AV1 dalam MP4), trek dubbing AAC + `loudnorm`, trek asli, subtitle `mov_text`, lalu `manifest.json`.

## Performa

| Mesin | RTF (ukur di repo ini) | Catatan |
| --- | --- | --- |
| VoxCPM2, RTX 4090 | ~0.30 | angka resmi OpenBMB |
| VoxCPM2, CPU 8 thread | ~28 | 7 detik ucapan ≈ 3,3 menit; praktis untuk klip pendek |
| Mesin `demo` | < 0.1 | hanya placeholder, untuk uji pipeline |

CPU bisa dipakai untuk mencoba, tetapi video panjang sebaiknya dijalankan di GPU atau lewat server vLLM-Omni (`VOXTUBE_TTS_BACKEND=http`).

## Uji

```bash
pytest -q          # 38 tes: parser subtitle, segmentasi, time-fit, fallback translator,
                   # pemilihan bahasa caption, upload, pipeline end-to-end (mesin demo),
                   # kasus bahasa sumber = target, dan REST API
```

Tes tidak memerlukan model VoxCPM maupun jaringan: media uji dibuat dengan ffmpeg, TTS memakai mesin `demo`, dan terjemahan memakai provider `identity`.

## Batasan & etika

- YouTube membatasi sebagian video (usia/region/bot check). Isi `VOXTUBE_YTDLP_COOKIES` atau unggah berkas sendiri.
- Tanpa `faster-whisper`, video tanpa caption tidak bisa ditranskrip (pasang dengan `uv pip install faster-whisper`).
- `VOXTUBE_ALLOW_LOCAL_SOURCES=0` disarankan bila UI/API diekspos ke publik, agar `source` tidak bisa menunjuk berkas di server.
- Kloning suara hanya untuk konten yang Anda miliki atau telah diizinkan; hormati hak suara pembicara asli, ToS YouTube, dan regulasi setempat.
- Kualitas time-fit turun bila terjemahan jauh lebih panjang dari aslinya — pengaturan `max_speed` dan prompt LLM membantu.

## Lisensi & kredit

Kode aplikasi: Apache-2.0. Model & pustaka TTS: [VoxCPM](https://github.com/OpenBMB/VoxCPM) oleh OpenBMB (Apache-2.0). Terima kasih untuk yt-dlp, ffmpeg, FastAPI.
