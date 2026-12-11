FROM python:3.14-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py price_model.pkl gear_model.pkl ./
EXPOSE 5000
CMD ["python", "app.py"]
