"""The dashboard rewrite for server_root_path stays inside the UI directory (fork #280)."""

from pathlib import Path

from litellm.proxy.proxy_server import _rewrite_ui_files_for_root_path


def test_real_files_are_rewritten_and_a_symlink_out_of_the_ui_directory_is_not(tmp_path: Path) -> None:
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    inside_file = ui_dir / "app.html"
    inside_file.write_text('src="/litellm-asset-prefix/bundle.js" /litellm/.well-known/litellm-ui-config', "utf-8")
    outside_file = outside_dir / "secret.html"
    outside_file.write_text('src="/litellm-asset-prefix/bundle.js"', encoding="utf-8")
    (ui_dir / "escape.html").symlink_to(outside_file)

    _rewrite_ui_files_for_root_path(str(ui_dir), "/litellm-asset-prefix", "/custom/root")

    assert inside_file.read_text("utf-8") == 'src="/custom/root/bundle.js" /custom/root/.well-known/litellm-ui-config'
    assert outside_file.read_text(encoding="utf-8") == 'src="/litellm-asset-prefix/bundle.js"'


def test_binary_assets_and_undecodable_files_are_left_alone(tmp_path: Path) -> None:
    ui_dir = tmp_path / "ui"
    ui_dir.mkdir()
    (ui_dir / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n/litellm-asset-prefix")
    (ui_dir / "blob.txt").write_bytes(b"\xff\xfe not utf8 /litellm-asset-prefix")

    _rewrite_ui_files_for_root_path(str(ui_dir), "/litellm-asset-prefix", "/custom/root")

    assert (ui_dir / "logo.png").read_bytes() == b"\x89PNG\r\n\x1a\n/litellm-asset-prefix"
    assert (ui_dir / "blob.txt").read_bytes() == b"\xff\xfe not utf8 /litellm-asset-prefix"
