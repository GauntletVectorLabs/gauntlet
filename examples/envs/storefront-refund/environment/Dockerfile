FROM python:3.12-slim
COPY shop/ /srv/shop/
RUN python3 /srv/shop/seed.py && mkdir -p /app/.browser
WORKDIR /app
EXPOSE 8080
CMD ["python3", "/srv/shop/server.py"]
