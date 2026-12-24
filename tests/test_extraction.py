from pathlib import Path

from faso_speech.extraction import load_text_blocks, strip_leading_item_number, write_csv
from faso_speech.parsers.app_builder import parse_text_blocks


def test_parse_text_blocks_preserves_inline_spans_and_br_line_breaks():
    html = (
        '<div class="txs" id="T1a">'
        '<span class="bd">1 </span><span class="bd">C</span><span class="bd">ɛɛ</span>'
        '<span class="bd"> d</span><span class="bd">ɔ</span>'
        '<span class="bd"> ka l</span><span class="bd">a</span><span class="bd">dilikan</span>'
        '<span class="bd">.</span>'
        "</div>"
        '<div class="txs" id="T1b">'
        "Pooli fu piiri njoppi kam gesel Laamɗo<br/>Ko liililoo<br/>Teeti kam leeɓoloy mum."
        "</div>"
    )
    blocks = parse_text_blocks(html, "dioula")
    assert [block.text for block in blocks] == [
        "1 Cɛɛ dɔ ka ladilikan.",
        "Pooli fu piiri njoppi kam gesel Laamɗo Ko liililoo Teeti kam leeɓoloy mum.",
    ]


def test_strip_leading_item_number():
    assert strip_leading_item_number("1 Cɛɛ dɔ ka ladilikan.") == "Cɛɛ dɔ ka ladilikan."
    assert strip_leading_item_number("45Artiiɓe mayi") == "Artiiɓe mayi"
    assert strip_leading_item_number("2 N siirin !") == "N siirin !"
    assert strip_leading_item_number("27 M vãng n vãng.") == "M vãng n vãng."
    assert strip_leading_item_number("42") == "42"
    assert strip_leading_item_number("Yɩɩ yʋʋm 10 poore.") == "Yɩɩ yʋʋm 10 poore."


def test_load_text_blocks_reparses_app_html_and_preserves_csv_language(tmp_path: Path):
    text_csv = tmp_path / "text.csv"
    write_csv(
        text_csv,
        [{"label": "1a", "language": "french", "text": "Écoutez m on conte !"}],
        ["label", "language", "text"],
    )
    app_html = tmp_path / "app.html"
    app_html.write_text(
        '<div class="txs" id="T1a">Écoutez m<span>on</span> conte !</div>',
        encoding="utf-8",
    )

    blocks = load_text_blocks({"text_path": str(text_csv), "app_html_path": str(app_html)})
    assert blocks["1a"] == {"label": "1a", "language": "french", "text": "Écoutez mon conte !"}

    fallback = load_text_blocks({"text_path": str(text_csv), "app_html_path": ""})
    assert fallback["1a"]["text"] == "Écoutez m on conte !"
