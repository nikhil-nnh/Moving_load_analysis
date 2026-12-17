# Moving Train Load — Render Deployment Package

This package deploys the v4 Gradio moving-train dashboard as a browser-based web application on Render.

## Included
- `app.py` — Simply supported / two-span continuous beam dashboard
- `requirements.txt` — Python dependencies
- `render.yaml` — Render Blueprint for a free web service

## Deploy on Render (no local Python setup required)

1. Extract this ZIP file.
2. Create a new GitHub repository. For a private/internal engineering tool, choose **Private**.
3. Upload `app.py`, `requirements.txt`, and `render.yaml` to the repository's root.
4. Open https://dashboard.render.com/ and sign in.
5. Select **New + → Blueprint** if you want Render to read `render.yaml`, or select **New + → Web Service** and connect the repository.
6. If deploying as a Web Service, use:
   - Runtime: `Python 3`
   - Build command: `pip install -r requirements.txt`
   - Start command: `python app.py`
   - Instance type: `Free`
7. Deploy. Render will provide a public `onrender.com` URL.

## Important free-tier behaviour

- Free Render web services spin down after 15 minutes without inbound traffic. The next visit wakes the service; Render currently says this can take about one minute.
- Free services have an ephemeral filesystem. The app does not save analysis data as a permanent database. Excel workbooks are generated for download during the session; do not treat the service filesystem as long-term storage.
- Render currently includes 750 free instance hours per workspace per calendar month. Monitor usage in the Render dashboard.
- The public URL is reachable by anyone who has it unless you add an authentication layer. Do not use it to expose confidential project data.
- This is a free-tier prototype/demo deployment, not a guaranteed always-on production service.

## Local run (optional)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

Then open the local URL shown by Gradio, typically http://127.0.0.1:7860.

## App contents and engineering scope

- Beam systems: simply supported, or two-span continuous.
- Moving train: WAG-9 Twin / WAG-12 (WAG-12B geometry representation), BOXN / BOBO-BOBRN proxy.
- Custom selected section for influence line, BM and SF.
- Current SFD/BMD, train crossing envelopes, reactions, axle position table and Excel export.

The vehicle/wagon geometry contains representative assumptions. Confirm exact rolling-stock drawings, axle loads, applicable dynamic allowance and bridge design provisions before relying on results for engineering decisions.
