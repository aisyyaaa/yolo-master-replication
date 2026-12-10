"""Demo replikasi YOLO-Master (CVPR 2026): deteksi objek + deteksi tumor otak MRI.

Jalankan:  python app.py            (lokal, buka http://127.0.0.1:7860)
           python app.py --share    (Colab/Kaggle, dapat link publik gradio.live)
Bobot yang dipakai (taruh di folder yang sama dengan app.py):
  YOLO-Master-v0.1-N.pt   bobot resmi YOLO-Master (COCO)
  yolo11n.pt              baseline (diunduh otomatis)
  mri_best.pt             model tumor otak hasil fine-tune sendiri (opsional)
"""
import os, sys, time, glob, shutil, subprocess, tempfile
import cv2, numpy as np, torch, gradio as gr
from ultralytics import YOLO

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
DEVICE = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
HW = torch.cuda.get_device_name(0) if torch.cuda.is_available() else ("Apple GPU (MPS)" if DEVICE == "mps" else "CPU")

URL = "https://github.com/Tencent/YOLO-Master/releases/download/YOLO-Master-v26.02/YOLO-Master-v0.1-N.pt"
if not os.path.exists("YOLO-Master-v0.1-N.pt"):
    import urllib.request; urllib.request.urlretrieve(URL, "YOLO-Master-v0.1-N.pt")

MODELS = {"YOLO-Master-N (CVPR 2026)": YOLO("YOLO-Master-v0.1-N.pt"), "YOLO11n (baseline)": YOLO("yolo11n.pt")}
MRI = YOLO("mri_best.pt") if os.path.exists("mri_best.pt") else None


def _run(model, bgr, conf):
    r = model.predict(bgr, conf=conf, device=DEVICE, verbose=False)[0]
    return r, r.plot()


def _label(img, text):
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (20, 20, 20), -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img


def compare_image(img, conf):
    if img is None:
        return None, None, "Upload gambar dulu."
    bgr = img[..., ::-1].copy()
    for m in MODELS.values():                       # warm-up supaya waktu tidak bias
        m.predict(bgr, conf=conf, device=DEVICE, verbose=False)
    outs, rows = [], []
    for name, m in MODELS.items():
        r, plot = _run(m, bgr, conf)
        outs.append(plot[..., ::-1])
        rows.append(f"| {name} | {len(r.boxes)} | {r.speed['inference']:.1f} ms |")
    table = f"**Perangkat:** {HW}\n\n| Model | Objek terdeteksi | Waktu inferensi |\n|---|---|---|\n" + "\n".join(rows)
    return outs[0], outs[1], table


def compare_video(path, conf, max_sec):
    if path is None:
        return None, "Upload video dulu."
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    n_max = int(fps * max_sec)
    tmp = tempfile.mkdtemp(); raw = os.path.join(tmp, "raw.mp4"); out = os.path.join(tmp, "perbandingan.mp4")
    writer, stats = None, {k: [] for k in MODELS}
    i = 0
    while i < n_max:
        ok, frame = cap.read()
        if not ok:
            break
        h = 480; frame = cv2.resize(frame, (int(frame.shape[1] * h / frame.shape[0]) // 2 * 2, h))
        panels = []
        for name, m in MODELS.items():
            r, plot = _run(m, frame, conf)
            stats[name].append(r.speed["inference"])
            panels.append(_label(plot, f"{name.split(' (')[0]}  |  {len(r.boxes)} objek  |  {r.speed['inference']:.0f} ms"))
        both = np.hstack(panels)
        if writer is None:
            writer = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (both.shape[1], both.shape[0]))
        writer.write(both); i += 1
    cap.release()
    if writer is None:
        return None, "Video tidak bisa dibaca."
    writer.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-c:v", "libx264", "-preset", "veryfast",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=False)
    final = out if os.path.exists(out) else raw
    rows = [f"| {n} | {np.median(t):.1f} ms | {1000 / np.median(t):.0f} FPS |" for n, t in stats.items()]
    table = (f"**Perangkat:** {HW} · {i} frame diproses\n\n| Model | Median inferensi | Setara |\n|---|---|---|\n" + "\n".join(rows))
    return final, table


def detect_mri(img, conf):
    if MRI is None:
        return None, "Model MRI (`mri_best.pt`) belum ada di folder aplikasi."
    if img is None:
        return None, "Upload citra MRI dulu."
    r = MRI.predict(img[..., ::-1].copy(), conf=conf, device=DEVICE, verbose=False)[0]
    r.names = {k: "tumor" for k in r.names}
    plot = r.plot()
    if len(r.boxes) == 0:
        txt = "Tidak ada area yang terdeteksi pada ambang keyakinan ini."
    else:
        rows = [f"| {i + 1} | {r.names[int(c)]} | {float(s):.2f} |" for i, (c, s) in enumerate(zip(r.boxes.cls, r.boxes.conf))]
        txt = "| # | Kelas | Keyakinan |\n|---|---|---|\n" + "\n".join(rows)
    return plot[..., ::-1], txt + f"\n\nWaktu inferensi: {r.speed['inference']:.1f} ms ({HW})"


COCO_EX = [[p] for p in sorted(glob.glob(os.path.join(HERE, "examples", "coco", "*.jpg")))]
MRI_EX = [[p] for p in sorted(glob.glob(os.path.join(HERE, "examples", "mri", "*.jpg")))]
VID_EX = [[p] for p in sorted(glob.glob(os.path.join(HERE, "examples", "video", "*.mp4")))]

with gr.Blocks(title="YOLO-Master Replication Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🔬 YOLO-Master Replication Demo\n"
        "Demo dari studi replikasi **YOLO-Master: MOE-Accelerated with Specialized Transformers for Enhanced "
        "Real-time Detection** (Lin et al., **CVPR 2026**).\n\n"
        "Hasil replikasi di COCO val2017: **YOLO-Master-N 43,1 mAP** vs YOLO11n 39,4 mAP · keunggulan terbesar di "
        "adegan padat (+4,3 mAP pada gambar >10 objek)."
    )
    with gr.Tab("📷 Bandingkan: Gambar"):
        with gr.Row():
            inp = gr.Image(label="Upload gambar", type="numpy", height=360)
            with gr.Column():
                conf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Ambang keyakinan (confidence)")
                btn = gr.Button("Deteksi", variant="primary")
                info = gr.Markdown()
        with gr.Row():
            o1 = gr.Image(label="YOLO-Master-N (CVPR 2026)", height=420)
            o2 = gr.Image(label="YOLO11n (baseline)", height=420)
        btn.click(compare_image, [inp, conf], [o1, o2, info])
        if COCO_EX:
            gr.Examples(COCO_EX, inputs=[inp], label="Contoh gambar")
    with gr.Tab("🎥 Bandingkan: Video"):
        with gr.Row():
            vin = gr.Video(label="Upload video (mp4)", height=320)
            with gr.Column():
                vconf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Ambang keyakinan (confidence)")
                vsec = gr.Slider(2, 30, 8, step=1, label="Durasi yang diproses (detik)")
                vbtn = gr.Button("Proses video", variant="primary")
                vinfo = gr.Markdown()
        vout = gr.Video(label="YOLO-Master-N (kiri) vs YOLO11n (kanan)", height=420)
        vbtn.click(compare_video, [vin, vconf, vsec], [vout, vinfo])
        if VID_EX:
            gr.Examples(VID_EX, inputs=[vin], label="Contoh video")
    with gr.Tab("🧠 Tumor Otak MRI"):
        gr.Markdown("Model YOLO-Master-N yang di-fine-tune pada dataset Brain Tumor (mAP50 0,975 · recall 0,951). "
                    "⚠️ *Demo edukasi, bukan alat diagnosis.*")
        with gr.Row():
            minp = gr.Image(label="Upload citra MRI", type="numpy", height=380)
            with gr.Column():
                mout = gr.Image(label="Hasil deteksi", height=380)
        with gr.Row():
            mconf = gr.Slider(0.05, 0.9, 0.25, step=0.05, label="Ambang keyakinan")
            mbtn = gr.Button("Deteksi tumor", variant="primary")
        minfo = gr.Markdown()
        mbtn.click(detect_mri, [minp, mconf], [mout, minfo])
        if MRI_EX:
            gr.Examples(MRI_EX, inputs=[minp], label="Contoh citra MRI (data validasi)")
    gr.Markdown("Paper: [CVPR 2026 Open Access](https://openaccess.thecvf.com/content/CVPR2026/html/Lin_YOLO-Master_MOE-Accelerated_with_Specialized_Transformers_for_Enhanced_Real-time_Detection_CVPR_2026_paper.html) · "
                "Kode resmi: [Tencent/YOLO-Master](https://github.com/Tencent/YOLO-Master)")

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, server_name="0.0.0.0" if "--share" in sys.argv else "127.0.0.1")
