from app import create_app

app = create_app()

if __name__ == "__main__":
    # Localhost only: phones reach the API through the frontend dev server's
    # /api proxy, so the biometric API is never exposed on the network directly.
    app.run(host="127.0.0.1", port=5000, debug=True)
