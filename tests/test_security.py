"""0.1.5 security fixes (SSDLC review 2026-12-16): graph ids stay inside the graphs folder (F1); MCP file arguments stay under the allowed folders (F2)."""
import pytest

from hvme import api


@pytest.mark.parametrize("gid", ["../x", "a/b", "..", ".hidden", "/etc/x", "a\\b", "", "a b", "-x", "매출/../x"])
def test_graph_id_rejects_paths(gid):
    with pytest.raises(ValueError):
        api._path(gid)


@pytest.mark.parametrize("gid", ["sales", "t", "kc_2026-12.v2", "매출_2026", "売上"])
def test_graph_id_accepts_names(gid):
    assert api._path(gid).parent == api.GRAPHS


def test_mcp_file_arguments_stay_under_allowed_roots(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from hvme.mcp import server
    inside, outside = tmp_path / "data", tmp_path / "other"
    inside.mkdir(); outside.mkdir()
    (inside / "a.csv").write_text("x,y\n0,1\n"); (outside / "b.csv").write_text("x,y\n0,1\n")
    monkeypatch.setenv("HVME_MCP_ROOTS", str(inside))
    assert server._file(str(inside / "a.csv")) == str((inside / "a.csv").resolve())
    assert server._file("") == ""
    for bad in (str(outside / "b.csv"), str(inside / ".." / "other" / "b.csv")):
        with pytest.raises(ValueError, match="HVME_MCP_ROOTS"):
            server._file(bad)
    with pytest.raises(ValueError):
        server._llm("replay:" + str(outside / "cache.json"))
    assert server._llm("") is None and server._llm("anthropic:claude-sonnet-5-5") == "anthropic:claude-sonnet-5-5"


def test_mcp_default_roots_skip_filesystem_root(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from hvme.mcp import server
    monkeypatch.delenv("HVME_MCP_ROOTS", raising=False)
    monkeypatch.setenv("HVME_HOME", str(tmp_path))
    monkeypatch.chdir("/")
    assert server._roots() == [tmp_path.resolve()]
    with pytest.raises(ValueError):
        server._file("/etc/hostname")
