import uvicorn


def main() -> None:
    uvicorn.run(
        "app.server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        env_file=".env",
    )


if __name__ == "__main__":
    main()
