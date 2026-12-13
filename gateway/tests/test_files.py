
async def test_key_cannot_read_other_keys_file_404(client, new_key, bearer):
    a, b = await new_key("a"), await new_key("b")
    r = await client.post(
        "/v1/files", files={"file": ("a.txt", b"secret", "text/plain")},
        headers=bearer(a["secret"]),
    )
    fid = r.json()["id"]
    assert (await client.get(f"/v1/files/{fid}", headers=bearer(b["secret"]))).status_code == 404
    assert (await client.delete(f"/v1/files/{fid}", headers=bearer(b["secret"]))).status_code == 404
    assert (await client.get(f"/v1/files/{fid}", headers=bearer(a["secret"]))).status_code == 200


async def test_upload_too_large_413(small_client, admin, tmp_path, bearer):
    r = await small_client.post(
        "/v1/files",
        files={"file": ("big.bin", b"x" * (2 * 1024 * 1024), "application/octet-stream")},
        headers=admin,
    )
    assert r.status_code == 413
    assert list((tmp_path / "files").iterdir()) == []  # partial file removed


async def test_upload_and_download_roundtrip(client, admin, tmp_path, bearer):
    data = bytes(range(256)) * 10
    r = await client.post(
        "/v1/files", files={"file": ("p.png", data, "image/png")}, headers=admin
    )
    assert r.status_code == 201
    rec = r.json()
    assert rec["id"].startswith("f_") and len(rec["id"]) == 18
    assert rec["size"] == len(data) and rec["kind"] == "input"
    g = await client.get(f"/v1/files/{rec['id']}", headers=admin)
    assert g.content == data and g.headers["content-type"] == "image/png"
    assert (tmp_path / "files" / rec["id"]).exists()
    assert (await client.delete(f"/v1/files/{rec['id']}", headers=admin)).status_code == 204
    assert not (tmp_path / "files" / rec["id"]).exists()
    assert (await client.get(f"/v1/files/{rec['id']}", headers=admin)).status_code == 404


async def test_unauthenticated_upload_401_nothing_written(client, tmp_path):
    r = await client.post("/v1/files", files={"file": ("a.txt", b"x" * 1000, "text/plain")})
    assert r.status_code == 401
    assert list((tmp_path / "files").iterdir()) == []


async def test_content_length_over_cap_413_without_reading_body(small_client, admin):
    async def body():
        raise AssertionError("body must not be read")
        yield b""

    r = await small_client.post(
        "/v1/files",
        content=body(),
        headers={**admin, "Content-Type": "multipart/form-data; boundary=x",
                 "Content-Length": str(2 * 1024 * 1024)},
    )
    assert r.status_code == 413


async def test_download_headers_hardened(client, admin):
    r = await client.post("/v1/files", files={"file": ("a.html", b"<b>", "text/html")}, headers=admin)
    g = await client.get(f"/v1/files/{r.json()['id']}", headers=admin)
    assert g.headers["x-content-type-options"] == "nosniff"
    assert g.headers["content-disposition"].startswith("attachment")


async def test_non_multipart_400(client, admin):
    r = await client.post("/v1/files", content=b"raw", headers=admin)
    assert r.status_code == 400


async def test_streaming_cap_413_without_content_length(small_client, admin, tmp_path):
    async def body():
        yield b'--b\r\nContent-Disposition: form-data; name="file"; filename="a"\r\n\r\n'
        for _ in range(3):
            yield b"x" * (512 * 1024)
        yield b"\r\n--b--\r\n"

    r = await small_client.post(
        "/v1/files", content=body(),
        headers={**admin, "Content-Type": "multipart/form-data; boundary=b"},
    )
    assert r.status_code == 413
    assert list((tmp_path / "files").iterdir()) == []
