@echo off
echo ============================================================
echo   CampusOS EdgeAI — 100%% On-Device Academic Intelligence
echo ============================================================
python -m venv .venv
call .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
python download_doc.py
echo.
echo [1] Pull local <4B SLM:  ollama pull qwen2.5:1.5b
echo [2] Launch Mission UI:   streamlit run app.py
echo [3] Run 25-Q Benchmark:  python evaluate.py --model qwen2.5:1.5b
pause
