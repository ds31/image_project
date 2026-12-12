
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
