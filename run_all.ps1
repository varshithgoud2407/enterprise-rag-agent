$envText = Get-Content ".env.example"
$env:GEMINI_API_KEY = (($envText | Where-Object { $_ -match '^GEMINI_API_KEY=' }) -replace '^GEMINI_API_KEY=', '')
$env:PINECONE_API_KEY = (($envText | Where-Object { $_ -match '^PINECONE_API_KEY=' }) -replace '^PINECONE_API_KEY=', '')
$env:API_BASE_URL = "http://127.0.0.1:8000"

$python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

Start-Process -FilePath $python -ArgumentList @("-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000") -WorkingDirectory $PSScriptRoot
Start-Sleep -Seconds 3
Start-Process -FilePath $python -ArgumentList @("-m", "streamlit", "run", "streamlit_app.py", "--server.address", "127.0.0.1", "--server.port", "8501") -WorkingDirectory $PSScriptRoot
