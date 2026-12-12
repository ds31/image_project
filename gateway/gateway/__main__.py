"""Launcher: `python -m gateway`."""

import uvicorn


def main() -> None:
    uvicorn.run(
        "gateway.main:create_app_from_env", factory=True, host="0.0.0.0", port=8080,
        log_config=None, access_log=False,
    )


if __name__ == "__main__":
    main()
