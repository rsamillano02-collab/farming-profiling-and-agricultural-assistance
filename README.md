# Bunawan Farmer Profiling & Assistance Dashboard

Files: app.py, generate_data.py, requirements.txt, bunawan_farmers.csv (SYNTHETIC, anonymous demo data).

## Run locally
1. Install Python 3.10+ and open a terminal in this folder.
2. python -m venv .venv
   - Windows: .venv\Scripts\activate
   - Mac/Linux: source .venv/bin/activate
3. pip install -r requirements.txt
4. (Optional) python generate_data.py   # recreates the 300-row synthetic CSV
5. streamlit run app.py                 # opens http://localhost:8501

## Use your real data
Upload your CSV in the sidebar. Required columns (exact names):
barangay, age_group (18-29, 30-39, 40-49, 50-59, 60+), sex, farm_size_ha, crop_type, land_tenure
(Owner/Tenant/Lessee), years_farming, assistance_type (seeds/fertilizer/equipment/training/none),
assistance_year (blank when none), assistance_count (0 when none).
Remove names, contact numbers and ID numbers BEFORE using the file. Or replace bunawan_farmers.csv with your file.

## Deploy on Streamlit Community Cloud
1. Create a GitHub account and a new PUBLIC repository (e.g. bunawan-farmer-dss).
2. Upload app.py, generate_data.py, requirements.txt, bunawan_farmers.csv (synthetic only!).
   Never push real farmer records to a public repo - upload them through the sidebar at demo time.
3. Go to share.streamlit.io and sign in with GitHub.
4. Click "Create app" -> pick the repo, branch main, main file path app.py.
5. (Advanced settings) choose Python 3.11 -> Deploy and wait for the build.
6. Share the app URL.
