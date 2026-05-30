# Email Spam Classifier - Streamlit Cloud Fixed

Required files are placed at the repository root:

- app.py
- model.pkl
- tfidf.pkl
- requirements.txt

Important:
1. Do not upload the ZIP file itself to GitHub.
2. Extract the ZIP first.
3. Upload the extracted files to the root of your GitHub repository.
4. Open Streamlit Cloud, go to Manage app, then Reboot app.
5. In logs, confirm it says it is installing from requirements.txt and collecting nltk.

If you still get ModuleNotFoundError for nltk, delete the existing Streamlit app and deploy it again from the same GitHub repo/branch with main file path: app.py.
