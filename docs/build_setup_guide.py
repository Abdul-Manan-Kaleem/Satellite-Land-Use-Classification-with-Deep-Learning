"""Build 'How to run this project on another PC/laptop' as a PDF (HTML -> PDF via Edge)."""
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]

CSS = """
@page{size:A4;margin:16mm 15mm 16mm 15mm;@bottom-center{content:counter(page);font:9pt Segoe UI,sans-serif;color:#888}}
*{box-sizing:border-box} body{font:10.5pt/1.55 'Segoe UI',Calibri,sans-serif;color:#1d2433}
h1{font-size:25pt;margin:0 0 2mm;color:#1b2a6b;letter-spacing:-.5px} h2{font-size:15pt;color:#fff;background:linear-gradient(90deg,#1b2a6b,#4f6df5);padding:2.4mm 4mm;border-radius:2mm;margin:8mm 0 4mm;page-break-after:avoid}
h3{font-size:11.5pt;color:#1b2a6b;margin:5mm 0 1.5mm;page-break-after:avoid} p{margin:0 0 2.6mm} ul,ol{margin:0 0 3mm 5mm;padding-left:4mm} li{margin-bottom:1.2mm}
.sub{color:#5b6483;font-size:12pt;margin-bottom:5mm}
pre{background:#0f172a;color:#e2e8f0;padding:3mm 4mm;border-radius:2mm;font:9.2pt/1.5 Consolas,'Courier New',monospace;margin:1.5mm 0 3.5mm;white-space:pre-wrap;page-break-inside:avoid}
pre .c{color:#7dd3fc} code{font-family:Consolas,monospace;font-size:9.4pt;background:#eef1ff;padding:.3mm 1.3mm;border-radius:1mm;color:#1b2a6b}
table{border-collapse:collapse;width:100%;margin:2mm 0 4mm;font-size:9.6pt;page-break-inside:avoid} th{background:#1b2a6b;color:#fff;text-align:left;padding:2mm 2.6mm} td{padding:1.8mm 2.6mm;border-bottom:1px solid #dfe3f0;vertical-align:top} tr:nth-child(even) td{background:#f6f7fc}
.box{background:#eef1ff;border-left:4px solid #6d7dff;padding:2.6mm 4mm;margin:2mm 0 4mm;border-radius:0 2mm 2mm 0;page-break-inside:avoid}
.box.g{background:#ecfdf5;border-color:#10b981}.box.w{background:#fffbeb;border-color:#f59e0b}
.step{display:inline-block;background:#4f6df5;color:#fff;border-radius:50%;width:6.2mm;height:6.2mm;text-align:center;line-height:6.2mm;font-size:9.5pt;font-weight:700;margin-right:2mm}
.pb{page-break-before:always} .two{display:grid;grid-template-columns:1fr 1fr;gap:4mm}
"""

def cmd(t): return "<pre>" + t.replace("¶", "\n").replace("¤", "\\").replace("¦", "'") + "</pre>"
WIN_CHEAT = cmd('cd "path¤to¤DeepLearning Project"¶.¤.venv¤Scripts¤Activate.ps1¶python app/app.py¶<span class="c"># open http://127.0.0.1:5000</span>')
MAC_CHEAT = cmd('cd "path/to/DeepLearning Project"¶source .venv/bin/activate¶python3 app/app.py¶<span class="c"># open http://127.0.0.1:5000</span>')

body = f"""
<h1>How to Run This Project on Another PC or Laptop</h1>
<div class="sub">Satellite Land-Use Classification (EuroSAT) · Lab 12 Capstone · Abdul Manan Kaleem, SAP 55762</div>

<div class="box"><b>What you will be able to do after this guide.</b> (A) open the <b>web app</b> and classify satellite images; (B) open and run the <b>Jupyter notebook</b>; (C) optionally <b>re-train</b> the models. Part A takes about 10 minutes and needs no GPU and no dataset. Parts B and C are optional.</div>

<h2>0. Pick your path</h2>
<table><tr><th>I want to…</th><th>Time</th><th>Needs</th><th>Go to</th></tr>
<tr><td><b>Show the web app</b> (demo to the professor)</td><td>~10 min</td><td>Python + a few packages, the project folder</td><td>Steps 1–5</td></tr>
<tr><td><b>Open the notebook</b> and read the saved results</td><td>~5 min extra</td><td>Jupyter, or just upload the .ipynb to Google Colab</td><td>Step 6</td></tr>
<tr><td><b>Re-run everything</b> (re-train the models)</td><td>~1 h on a GPU, several hours on a CPU</td><td>Dataset download (95 MB), ideally a GPU or Colab</td><td>Steps 7–8</td></tr>
<tr><td><b>No installation at all</b></td><td>-</td><td>Open the report PDF and PPTX</td><td>Step 9</td></tr></table>

<h2>1. Copy the project to the other computer</h2>
<p>The whole project is one folder named <code>DeepLearning Project</code>. Copy it with a USB drive, Google Drive, OneDrive or a zip file.</p>
<table><tr><th>Folder / file</th><th>Needed for the web app?</th><th>Copy it?</th></tr>
<tr><td><code>app/</code> (web app and 30 demo images)</td><td>Yes</td><td>Yes</td></tr>
<tr><td><code>src/</code> (data, model and training code)</td><td>Yes</td><td>Yes</td></tr>
<tr><td><code>models/</code> (trained weights: <code>resnet18_tl.pt</code>, the final model, 43 MB, and <code>ood_stats.npz</code>, the \"not a satellite image\" check; <b>both are required</b>)</td><td>Yes</td><td>Yes</td></tr>
<tr><td><code>outputs/metrics.json</code> (shown on the app's comparison chart)</td><td>Recommended</td><td>Yes (copy all of <code>outputs/</code>)</td></tr>
<tr><td><code>notebooks/</code>, <code>report/</code>, <code>presentation/</code>, <code>README.md</code>, <code>requirements.txt</code></td><td>No (deliverables)</td><td>Yes</td></tr>
<tr><td><code>.venv-dml/</code> (a virtual environment tied to the original PC, very large)</td><td>No</td><td><b>No, skip it</b></td></tr>
<tr><td><code>data/</code> (EuroSAT images, ~100 MB + cache)</td><td>No</td><td>Skip (re-downloads automatically if you re-train)</td></tr></table>
<div class="box w"><b>Important.</b> Never copy <code>.venv-dml</code>. Python environments are not portable between computers; you will create a fresh one in Step 3.</div>

<h2>2. Install Python</h2>
<p>Use <b>Python 3.10, 3.11 or 3.12</b> (64-bit). The project was built and tested on Python 3.10.</p>
<table><tr><th>System</th><th>How</th></tr>
<tr><td>Windows</td><td>Download from <code>python.org/downloads</code>. In the installer <b>tick "Add python.exe to PATH"</b>, then Install Now.</td></tr>
<tr><td>macOS</td><td>Download the installer from <code>python.org</code>, or run <code>brew install python@3.11</code>.</td></tr>
<tr><td>Linux (Ubuntu/Debian)</td><td><code>sudo apt install python3 python3-venv python3-pip</code></td></tr></table>
<p>Check it worked (open a <b>new</b> terminal: PowerShell on Windows, Terminal on Mac/Linux):</p>
{cmd("python --version          <span class='c'># Mac/Linux: python3 --version</span>")}
<p>It should print <code>Python 3.10.x</code> or newer. If Windows says "python is not recognized", reinstall and tick the PATH box, or use <code>py --version</code> instead.</p>

<h2 class="pb">3. Create a virtual environment and install packages</h2>
<p>Open a terminal <b>inside the project folder</b> (Windows: open the folder in File Explorer, click the address bar, type <code>powershell</code>, press Enter).</p>
<h3><span class="step">a</span>Create and activate the environment</h3>
<div class="two"><div><b>Windows (PowerShell)</b>{cmd("python -m venv .venv¶.¤.venv¤Scripts¤Activate.ps1")}</div>
<div><b>macOS / Linux</b>{cmd("python3 -m venv .venv¶source .venv/bin/activate")}</div></div>
<p>The prompt now starts with <code>(.venv)</code>. If PowerShell refuses to run the script, run this once and retry: <code>Set-ExecutionPolicy -Scope CurrentUser RemoteSigned</code></p>

<h3><span class="step">b</span>Install PyTorch (choose ONE line for your hardware)</h3>
<table><tr><th>Your computer</th><th>Command</th></tr>
<tr><td><b>No dedicated GPU</b> / any laptop (works everywhere, simplest, enough for the web app)</td><td><code>pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu</code></td></tr>
<tr><td><b>NVIDIA GPU</b> (GeForce / RTX / GTX)</td><td>Open <code>pytorch.org/get-started/locally</code>, choose your OS and CUDA version, copy the command it shows. Example: <code>pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121</code></td></tr>
<tr><td><b>AMD / Intel GPU on Windows</b> (what the original PC uses: Radeon RX 560)</td><td><code>pip install torch==2.4.1 torchvision==0.19.1 torch-directml</code><br>(needs Python 3.10, 3.11 or 3.12; then see Step 7 for <code>EURO_DEVICE</code>)</td></tr>
<tr><td><b>Apple Mac</b> (M1/M2/M3 or Intel)</td><td><code>pip install torch torchvision</code> (the project code runs on the CPU on a Mac, which is fine for the web app)</td></tr></table>
<h3><span class="step">c</span>Install the other packages</h3>
{cmd("pip install numpy pandas scikit-learn matplotlib seaborn pillow flask")}
<p>(<code>pip install -r requirements.txt</code> installs the same list, but would also pull a default PyTorch, so use the lines above if you chose a special build in 3b.)</p>
<h3><span class="step">d</span>Quick check</h3>
{cmd('python -c "import torch, torchvision, flask, sklearn; print(¦all good¦, torch.__version__)"')}
<div class="box g">If it prints <code>all good</code> and a version number, the installation is complete.</div>

<h2>4. Start the web app</h2>
<p>From the project folder, with the environment active:</p>
{cmd("python app/app.py")}
<p>Wait about 10–20 seconds (the first start loads the model). When you see <code>Running on http://127.0.0.1:5000</code>, open this address in <b>Chrome, Edge or Firefox</b>:</p>
{cmd("http://127.0.0.1:5000")}
<p>To stop the app, click the terminal and press <b>Ctrl + C</b>.</p>

<h2>5. Using the web app</h2>
<ol>
<li><b>Try a sample:</b> click any thumbnail under "or try a held-out test sample" (use the class tabs to see all 30 images). The scan animation plays, then the prediction appears.</li>
<li><b>Upload your own image:</b> drag a satellite photo onto the dashed box, or click it to browse. Square, top-down satellite tiles work best (the model was trained on 64×64 Sentinel-2 images). Any PNG or JPG is accepted; non-images show an error message.</li>
<li><b>Read the result:</b> the big ring is the confidence; the left image is the 64×64 input; the right image is the <b>Grad-CAM</b> heat-map (red = where the network looked most); the bars show the top-5 classes. A yellow "Low confidence" badge means the prediction should be double-checked.</li>
<li>Scroll down to see the comparison of all four trained models and the 10 classes.</li>
<li><b>Safety check:</b> click one of the red buttons (Portrait, Street scene, Flower) under the samples. The app answers <b>"Not a satellite image"</b> instead of inventing a land-use label. Uploading a normal photo does the same.</li></ol>
<h3>Optional: open the app from a phone or another laptop on the same Wi-Fi</h3>
<p>Open <code>app/app.py</code>, go to the last line and change <code>host="127.0.0.1"</code> to <code>host="0.0.0.0"</code>. Restart the app, find the host computer's IP address (Windows: <code>ipconfig</code>, Mac/Linux: <code>ifconfig</code>), and on the other device open <code>http://THAT-IP:5000</code>. Allow Python through the firewall if asked. Switch back to <code>127.0.0.1</code> afterwards.</p>

<h2 class="pb">6. Open the notebook</h2>
<h3>Option 1: Google Colab (no installation, easiest)</h3>
<ol><li>Go to <code>colab.research.google.com</code> and sign in with a Google account.</li>
<li><b>File → Upload notebook</b> and choose <code>notebooks/Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.ipynb</code>. The saved results are already visible.</li>
<li>To run it again: <b>Runtime → Change runtime type → T4 GPU</b>, then <b>Runtime → Run all</b>. The notebook downloads the dataset by itself, and the code needed is already inside it, so you do not need to upload the other folders.</li></ol>
<h3>Option 2: Jupyter on your computer</h3>
{cmd("pip install jupyter¶jupyter notebook notebooks/Abdul_Manan_Kaleem_55762_ANN_DL_Lab12_Capstone.ipynb")}
<p>A browser tab opens. Use <b>Kernel → Restart &amp; Run All</b> to execute everything. <b>Warning:</b> a full run trains all models and takes about 1 hour with a GPU and several hours on a CPU. To only <i>read</i> the results, just open the file without running it, or open the PDF version.</p>

<h2>7. (Optional) Re-train the models</h2>
<p>You do <b>not</b> need this for the demo; the trained weights are already in <code>models/</code>. If you want to repeat the training:</p>
{cmd("python src/run_experiments.py baseline cnn ablation lr resnet   <span class='c'># trains everything</span>¶python src/evaluate.py                                          <span class='c'># test metrics + all figures</span>")}
<p>You can also train one stage at a time, e.g. <code>python src/run_experiments.py resnet</code>. The first run downloads and unzips EuroSAT (95 MB) automatically through the notebook; for the scripts, download it once from <code>zenodo.org/records/7711810</code> (file <code>EuroSAT_RGB.zip</code>) and unzip it so the folders end up at <code>data/EuroSAT/EuroSAT_RGB/AnnualCrop</code>, <code>.../Forest</code>, and so on.</p>
<h3>Choosing the device</h3>
<table><tr><th>Hardware</th><th>What happens</th></tr>
<tr><td>NVIDIA GPU + CUDA PyTorch</td><td>Used automatically, nothing to set.</td></tr>
<tr><td>AMD/Intel GPU on Windows (DirectML)</td><td>Set the device before running: PowerShell <code>$env:EURO_DEVICE="dml"</code>, then run the command. (Measured on the original RX 560: about 7× faster than the CPU for ResNet18.)</td></tr>
<tr><td>No GPU / Mac</td><td>Uses the CPU automatically. Expect hours for the full set; the ResNet18 stage alone is the slowest (about 3.4 s per batch on the original 8-core CPU).</td></tr></table>
<p>Training uses fixed random seeds, but the numbers can differ by a few tenths of a percent between machines and devices. That is normal.</p>

<h2>8. (Optional) Re-generate the report and slides</h2>
<p>The finished PDF report and PowerPoint are already in the folder. If you retrain and want fresh ones:</p>
{cmd("pip install python-pptx¶python report/generate_report.py          <span class='c'># needs Microsoft Edge on Windows</span>¶python presentation/build_pptx.py")}

<h2>9. Just want to look at the results?</h2>
<ul><li><code>report/Capstone_Project_Report.pdf</code>: the full step-by-step report.</li>
<li><code>presentation/Capstone_Presentation.pptx</code>: the slides (open in PowerPoint, Google Slides or LibreOffice).</li>
<li><code>notebooks/…Capstone.pdf</code>: the executed notebook as a PDF.</li>
<li><code>outputs/figures/</code>: all charts as PNG images; <code>outputs/screenshots/</code>: web-app screenshots.</li></ul>

<h2>10. Troubleshooting</h2>
<table><tr><th>Problem</th><th>Fix</th></tr>
<tr><td><code>python</code> is not recognized (Windows)</td><td>Reinstall Python and tick "Add to PATH", or use <code>py</code> instead of <code>python</code>. Open a new terminal afterwards.</td></tr>
<tr><td><code>ModuleNotFoundError: No module named 'torch'</code> (or flask, sklearn…)</td><td>The environment is not active or a package is missing. Activate it (Step 3a, the prompt must show <code>(.venv)</code>) and repeat the installs.</td></tr>
<tr><td><code>FileNotFoundError … resnet18_tl.pt</code> or <code>ood_stats.npz</code></td><td>The <code>models/</code> folder was not copied. Copy both files from the original project (or recreate the second with <code>python src/ood.py</code>, which needs the dataset).</td></tr>
<tr><td>Port 5000 is already in use (common on macOS because AirPlay uses it)</td><td>Edit the last line of <code>app/app.py</code>: change <code>port=5000</code> to <code>port=5050</code>, then open <code>http://127.0.0.1:5050</code>.</td></tr>
<tr><td>Browser shows "site can't be reached"</td><td>The app is still loading (wait 20 s) or the terminal closed. Check the terminal shows "Running on http://127.0.0.1:5000".</td></tr>
<tr><td>Sample thumbnails are missing</td><td>The <code>app/static/samples</code> folder was not copied, or run <code>python app/make_samples.py</code> (needs the dataset).</td></tr>
<tr><td>Predictions are slow (1–2 s)</td><td>Normal on an old CPU, mainly the first request. Later requests are faster.</td></tr>
<tr><td><code>pip install</code> is very slow or times out</td><td>Slow internet: PyTorch is a large download (200 MB to 2 GB). Let it finish, or retry. The CPU build is the smallest.</td></tr>
<tr><td>Training is extremely slow</td><td>You are on the CPU. Use Google Colab with a free T4 GPU (Step 6, Option 1) or an NVIDIA machine.</td></tr>
<tr><td><code>torch-directml</code> fails to install</td><td>It needs Python 3.10–3.12 and exactly <code>torch==2.4.1</code>. If it still fails, skip it and use the CPU build; the web app does not need a GPU.</td></tr></table>

<h2>11. Cheat sheet (after the first-time setup)</h2>
<div class="two"><div><b>Windows</b>{WIN_CHEAT}</div>
<div><b>macOS / Linux</b>{MAC_CHEAT}</div></div>
<p style="color:#5b6483;font-size:9.5pt">Project: Abdul Manan Kaleem · SAP 55762 · BSCS · Riphah International University, Islamabad Campus · ANN &amp; Deep Learning, Lab 12 (Instructor: Mr. Tajamul Shahzad).</p>
"""
doc = f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>How to Run the Project</title><style>{CSS}</style></head><body>{body}</body></html>"
hp = ROOT / "docs" / "setup_guide.html"; hp.write_text(doc, encoding="utf-8")
pdf = ROOT / "docs" / "How_To_Run_This_Project.pdf"
subprocess.run([r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}", hp.as_uri()], check=True, timeout=120)
print(pdf, pdf.stat().st_size // 1024, "KB")
