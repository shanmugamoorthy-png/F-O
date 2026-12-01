FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 TZ=Asia/Kolkata
WORKDIR /app
RUN pip install --no-cache-dir streamlit pandas numpy requests tzdata
COPY app.py btst.py wmom.py pattern.py sectors.csv ./
COPY pat_canvas ./pat_canvas
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
