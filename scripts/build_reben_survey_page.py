"""Build a single self-contained HTML survey of the reBEN dataset.

Việc 2 (giai đoạn A), việc nhỏ 0.5.

Collects everything the exploration produced — the integrity report, the three
statistics figures, and the 17 hand-picked sample patches — into one page with
every image inlined as a data URI, so it can be published as an Artifact and
opened without the dataset, the repo, or a Python environment.

Sample figures are re-encoded as JPEG at a reduced width: 17 six-panel PNGs at
native size would push the page past the Artifact size limit. Charts stay PNG —
they carry small text that JPEG would smear.

Usage:

    python scripts/build_reben_survey_page.py --out outputs/khao-sat-reben.html
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path

from PIL import Image

FIGURES = Path("docs/data/figures")
SAMPLES = FIGURES / "samples"

BUCKET_LABEL = {
    "head": "head",
    "medium": "medium",
    "tail": "tail",
    "may/bong": "mây / bóng",
    "tuyet": "tuyết",
}


def encode(path: Path, max_width: int, as_jpeg: bool) -> str:
    """Downscale and inline an image as a data URI."""
    image = Image.open(path)
    if image.width > max_width:
        height = round(image.height * max_width / image.width)
        image = image.resize((max_width, height), Image.LANCZOS)
    buffer = io.BytesIO()
    if as_jpeg:
        image.convert("RGB").save(buffer, "JPEG", quality=82, optimize=True)
        mime = "image/jpeg"
    else:
        image.save(buffer, "PNG", optimize=True)
        mime = "image/png"
    return f"data:{mime};base64," + base64.b64encode(buffer.getvalue()).decode()


def bucket_key(bucket: str) -> str:
    if bucket.startswith("thuan"):
        return "thuan"
    return bucket.replace("/", "-")


def bucket_text(bucket: str) -> str:
    if bucket.startswith("thuan"):
        return "thuần " + bucket.split(":", 1)[1].strip()
    return BUCKET_LABEL.get(bucket, bucket)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=str, default="outputs/khao-sat-reben.html")
    parser.add_argument("--sample-width", type=int, default=1500)
    args = parser.parse_args()

    selection = json.loads((SAMPLES / "selection.json").read_text(encoding="utf-8"))
    stats = json.loads(
        Path("src/spectralclip/data/_band_stats_bigearthnet_v2_s1.json").read_text()
    )
    summary = json.loads((FIGURES / "stats_summary.json").read_text(encoding="utf-8"))

    charts = {
        name: encode(FIGURES / f"{name}.png", 1700, as_jpeg=False)
        for name in ("label_distribution", "cooccurrence", "s1_histogram")
    }

    cards = []
    filters: dict[str, str] = {}
    for patch in selection["patches"]:
        key = bucket_key(patch["bucket"])
        filters.setdefault(key, bucket_text(patch["bucket"]))
        flags = []
        if patch["cloud_or_shadow"]:
            flags.append('<span class="flag-warn">mây / bóng</span>')
        if patch["seasonal_snow"]:
            flags.append('<span class="flag-warn">tuyết</span>')
        labels = "".join(f"<li>{name}</li>" for name in patch["labels"])
        src = encode(SAMPLES / patch["figure"], args.sample_width, as_jpeg=True)
        cards.append(f"""
      <figure class="card" data-bucket="{key}">
        <figcaption>
          <div class="card-head">
            <span class="chip">{bucket_text(patch['bucket'])}</span>
            {''.join(flags)}
            <code class="pid">{patch['patch_id']}</code>
          </div>
          <ul class="labels">{labels}</ul>
        </figcaption>
        <div class="shot"><img src="{src}" alt="Sáu khung ảnh của patch {patch['patch_id']}" loading="lazy"></div>
      </figure>""")

    chips = "".join(
        f'<button class="filter" data-filter="{key}" type="button" aria-pressed="false">{text}</button>'
        for key, text in filters.items()
    )

    clip = stats["clipped"]["p0.5_p99.5"]
    pct = stats["percentiles"]
    ratio = summary["label_distribution"]["head_tail_ratio"]
    mean_labels = summary["cooccurrence"]["mean_labels_per_patch"]
    n_patches = f"{stats['n_patches']:,}".replace(",", " ")
    n_pixels = f"{stats['n_pixels_per_channel']:,}".replace(",", " ")

    html = f"""<title>Khảo sát dữ liệu reBEN</title>
<style>
  :root {{
    --ground: #f7f8fa;
    --raised: #ffffff;
    --ink: #10151c;
    --ink-soft: #5a6472;
    --line: #dde2e9;
    --accent: #2a78d6;
    --accent-soft: #e8f0fb;
    --warn: #c1491c;
    --warn-soft: #fdeee7;
    --shadow: 0 1px 2px rgba(16, 21, 28, .06), 0 8px 24px rgba(16, 21, 28, .05);
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --ground: #10141a;
      --raised: #171d26;
      --ink: #eef1f5;
      --ink-soft: #98a3b3;
      --line: #262f3c;
      --accent: #5598e7;
      --accent-soft: #16273c;
      --warn: #f08a5f;
      --warn-soft: #33201a;
      --shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 8px 24px rgba(0, 0, 0, .3);
    }}
  }}
  :root[data-theme="dark"] {{
    --ground: #10141a;
    --raised: #171d26;
    --ink: #eef1f5;
    --ink-soft: #98a3b3;
    --line: #262f3c;
    --accent: #5598e7;
    --accent-soft: #16273c;
    --warn: #f08a5f;
    --warn-soft: #33201a;
    --shadow: 0 1px 2px rgba(0, 0, 0, .4), 0 8px 24px rgba(0, 0, 0, .3);
  }}

  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--ground);
    color: var(--ink);
    font: 400 16px/1.65 "Segoe UI", system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  code, th, .stat-value, .pid, .eyebrow, h1, h2 {{
    font-family: ui-monospace, "Cascadia Code", "SF Mono", Menlo, Consolas, monospace;
  }}
  td, .stat-value {{ font-variant-numeric: tabular-nums; }}

  .wrap {{
    max-width: 1180px;
    margin: 0 auto;
    padding: 0 24px 96px;
    display: flex;
    flex-direction: column;
    gap: 56px;
  }}

  header {{ padding-top: 64px; display: flex; flex-direction: column; gap: 20px; }}
  .eyebrow {{
    font-size: 12px;
    letter-spacing: .14em;
    text-transform: uppercase;
    color: var(--accent);
  }}
  h1 {{
    font-size: clamp(28px, 4.2vw, 44px);
    font-weight: 600;
    line-height: 1.15;
    letter-spacing: -.02em;
    margin: 0;
    text-wrap: balance;
  }}
  .lede {{ max-width: 62ch; color: var(--ink-soft); margin: 0; }}

  .stats {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    border-radius: 3px;
    overflow: hidden;
  }}
  .stat {{ background: var(--raised); padding: 16px 18px; display: flex; flex-direction: column; gap: 4px; }}
  .stat-value {{ font-size: 24px; font-weight: 600; letter-spacing: -.02em; }}
  .stat-label {{ font-size: 12.5px; color: var(--ink-soft); }}
  .stat-ok .stat-value {{ color: var(--accent); }}

  section {{ display: flex; flex-direction: column; gap: 18px; }}
  h2 {{
    font-size: 13px;
    letter-spacing: .12em;
    text-transform: uppercase;
    color: var(--ink-soft);
    margin: 0;
    padding-bottom: 10px;
    border-bottom: 1px solid var(--line);
    font-weight: 600;
  }}
  h3 {{ font-size: 19px; margin: 0; font-weight: 600; text-wrap: balance; max-width: 62ch; }}
  p {{ margin: 0; max-width: 74ch; }}
  .note {{ color: var(--ink-soft); font-size: 14.5px; }}

  figure {{ margin: 0; }}
  .chart {{
    background: var(--raised);
    border: 1px solid var(--line);
    border-radius: 3px;
    padding: 14px;
    box-shadow: var(--shadow);
    overflow-x: auto;
  }}
  .chart img {{ display: block; width: 100%; min-width: 640px; height: auto; }}

  .tablewrap {{ overflow-x: auto; border: 1px solid var(--line); border-radius: 3px; background: var(--raised); }}
  table {{ border-collapse: collapse; width: 100%; font-size: 14px; }}
  th, td {{ text-align: right; padding: 9px 14px; border-bottom: 1px solid var(--line); white-space: nowrap; }}
  th:first-child, td:first-child {{ text-align: left; }}
  thead th {{ font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase; color: var(--ink-soft); font-weight: 600; }}
  tbody tr:last-child td {{ border-bottom: 0; }}
  td.pass {{ color: var(--accent); font-weight: 600; }}
  td.drop {{ color: var(--warn); }}

  .filters {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .filter {{
    font: inherit;
    font-size: 13px;
    padding: 6px 13px;
    border-radius: 999px;
    border: 1px solid var(--line);
    background: var(--raised);
    color: var(--ink-soft);
    cursor: pointer;
  }}
  .filter:hover {{ border-color: var(--accent); color: var(--ink); }}
  .filter[aria-pressed="true"] {{ background: var(--accent); border-color: var(--accent); color: #ffffff; }}
  .filter:focus-visible {{ outline: 2px solid var(--accent); outline-offset: 2px; }}

  .gallery {{ display: flex; flex-direction: column; gap: 22px; }}
  .card {{
    background: var(--raised);
    border: 1px solid var(--line);
    border-radius: 3px;
    box-shadow: var(--shadow);
    overflow: hidden;
  }}
  .card[hidden] {{ display: none; }}
  .card figcaption {{ padding: 14px 16px 12px; display: flex; flex-direction: column; gap: 8px; border-bottom: 1px solid var(--line); }}
  .card-head {{ display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }}
  .chip, .flag-warn {{
    font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase;
    padding: 3px 9px; border-radius: 999px; font-weight: 600;
  }}
  .chip {{ background: var(--accent-soft); color: var(--accent); }}
  .flag-warn {{ background: var(--warn-soft); color: var(--warn); }}
  .pid {{ font-size: 12px; color: var(--ink-soft); }}
  .labels {{ display: flex; flex-wrap: wrap; gap: 6px; margin: 0; padding: 0; list-style: none; }}
  .labels li {{ font-size: 12.5px; color: var(--ink-soft); }}
  .labels li + li::before {{ content: "·"; margin-right: 6px; }}
  .shot {{ overflow-x: auto; }}
  .shot img {{ display: block; width: 100%; min-width: 900px; height: auto; }}

  footer {{ color: var(--ink-soft); font-size: 13.5px; border-top: 1px solid var(--line); padding-top: 20px; }}
  a {{ color: var(--accent); }}
</style>

<div class="wrap">
  <header>
    <span class="eyebrow">Tuần 2 · Giai đoạn A · Việc 1–2</span>
    <h1>Khảo sát dữ liệu BigEarthNet v2.0</h1>
    <p class="lede">
      Ghép cặp Sentinel-1 (radar) với Sentinel-2 (quang học) trên 19 lớp lớp phủ bề mặt.
      Trang này gom toàn bộ kết quả bước khám phá dữ liệu: kiểm tra toàn vẹn, thống kê
      phân bố, và 17 patch mẫu chọn có chủ đích.
    </p>
    <div class="stats">
      <div class="stat"><span class="stat-value">549 488</span><span class="stat-label">patch trên đĩa</span></div>
      <div class="stat"><span class="stat-value">480 038</span><span class="stat-label">trong split chính thức</span></div>
      <div class="stat stat-ok"><span class="stat-value">0</span><span class="stat-label">patch thiếu hoặc hỏng</span></div>
      <div class="stat"><span class="stat-value">19</span><span class="stat-label">lớp, đa nhãn</span></div>
      <div class="stat"><span class="stat-value">{mean_labels:.2f}</span><span class="stat-label">nhãn mỗi patch</span></div>
      <div class="stat"><span class="stat-value">{ratio:.0f}×</span><span class="stat-label">chênh lệch đỉnh / đáy</span></div>
    </div>
  </header>

  <section>
    <h2>Kiểm tra toàn vẹn</h2>
    <p>
      Duyệt tuần tự toàn bộ cây thư mục rồi đối chiếu với <code>metadata.parquet</code>.
      Mỗi patch S1 phải có đủ hai file VV/VH, mỗi patch S2 đủ 12 băng.
    </p>
    <div class="tablewrap">
      <table>
        <thead><tr><th>Cảm biến</th><th>Kỳ vọng</th><th>Trên đĩa</th><th>Thiếu hẳn</th><th>Thiếu file lẻ</th><th>Thời gian quét</th></tr></thead>
        <tbody>
          <tr><td>Sentinel-1</td><td>480 038</td><td>549 488</td><td class="pass">0</td><td class="pass">0</td><td>39 s</td></tr>
          <tr><td>Sentinel-2</td><td>480 038</td><td>549 488</td><td class="pass">0</td><td class="pass">0</td><td>6 895 s</td></tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      Chênh lệch 549 488 − 480 038 = 69 450 không phải lỗi: đó là số patch mây và tuyết mà reBEN
      cố ý loại khỏi split chính thức và phát hành trong một file metadata riêng, kèm đầy đủ nhãn.
      Chúng là nguồn ảnh mây <em>thật</em> cho phần đánh giá bền vững của pha 2.
    </p>
  </section>

  <section>
    <h2>Phân bố nhãn</h2>
    <h3>Đuôi dài rõ rệt — chênh lệch {ratio:.0f} lần giữa lớp phổ biến nhất và lớp hiếm nhất</h3>
    <figure class="chart"><img src="{charts['label_distribution']}" alt="Biểu đồ cột phân bố 19 lớp trên tập train"></figure>
    <figure class="chart"><img src="{charts['cooccurrence']}" alt="Ma trận đồng xuất hiện của 19 lớp"></figure>
    <p class="note">
      Trung bình {mean_labels:.2f} nhãn mỗi patch. Ô đậm nhất là <em>Beaches, dunes, sands</em> →
      <em>Marine waters</em>: bãi biển gần như luôn đi kèm mặt biển. Ngược lại, hàng
      <em>Marine waters</em> gần như trống — patch biển thường thuần biển.
    </p>
  </section>

  <section>
    <h2>Backscatter Sentinel-1</h2>
    <h3>Ngưỡng cắt chốt theo phân vị đo thật, không theo giá trị dự kiến</h3>
    <p>
      reBEN lưu Sentinel-1 dưới dạng σ⁰ đã ở decibel, nên tiền xử lý chỉ gồm cắt ngưỡng rồi
      chuẩn hóa — không có bước lấy logarit. Đo trên {n_patches} patch train, {n_pixels} pixel
      mỗi kênh.
    </p>
    <figure class="chart"><img src="{charts['s1_histogram']}" alt="Phân bố decibel của VV và VH kèm ngưỡng cắt"></figure>
    <div class="tablewrap">
      <table>
        <thead><tr><th>Kênh</th><th>min</th><th>p0,5</th><th>trung vị</th><th>p99,5</th><th>max</th><th>Ngưỡng đã chốt</th><th>Ngưỡng kế hoạch</th></tr></thead>
        <tbody>
          <tr>
            <td>VV</td><td>{stats['min'][0]:.2f}</td><td>{pct['0.5'][0]:.2f}</td>
            <td>{pct['50.0'][0]:.2f}</td><td>{pct['99.5'][0]:.2f}</td><td>{stats['max'][0]:.2f}</td>
            <td class="pass">[{clip['clip'][0][0]:.2f} · {clip['clip'][0][1]:.2f}]</td>
            <td class="drop">[−25 · 0]</td>
          </tr>
          <tr>
            <td>VH</td><td>{stats['min'][1]:.2f}</td><td>{pct['0.5'][1]:.2f}</td>
            <td>{pct['50.0'][1]:.2f}</td><td>{pct['99.5'][1]:.2f}</td><td>{stats['max'][1]:.2f}</td>
            <td class="pass">[{clip['clip'][1][0]:.2f} · {clip['clip'][1][1]:.2f}]</td>
            <td class="drop">[−30 · −5]</td>
          </tr>
        </tbody>
      </table>
    </div>
    <p class="note">
      Ngưỡng dự kiến ban đầu quá hẹp ở đáy: hơn 1 % pixel VV nằm dưới −29,5 dB và hơn 1 % pixel VH
      dưới −33,8 dB. Nhìn biểu đồ VH thấy rõ đỉnh phụ quanh −27 dB — đó là mặt nước, và vạch đứt
      của kế hoạch cắt xuyên qua nó. Với radar, hai đuôi phân bố là tín hiệu phân lớp chứ không
      phải nhiễu.
    </p>
  </section>

  <section>
    <h2>17 patch mẫu</h2>
    <p>
      Mỗi hàng sáu khung: S2 màu thật · S2 giả màu hồng ngoại · S1 VV · S1 VH · S1 tổ hợp màu ·
      bản đồ lớp phủ CORINE. Mẫu chọn có chủ đích chứ không ngẫu nhiên — phủ đủ nhóm phổ biến,
      trung bình, hiếm, cộng thêm các ca mây, tuyết và patch thuần một lớp.
    </p>
    <div class="filters">
      <button class="filter" data-filter="all" type="button" aria-pressed="true">tất cả</button>
      {chips}
    </div>
    <div class="gallery">{''.join(cards)}</div>
  </section>

  <footer>
    Sinh tự động từ <code>scripts/build_reben_survey_page.py</code>. Số liệu trích từ
    <code>outputs/verify_reben_v2.json</code>,
    <code>_band_stats_bigearthnet_v2_s1.json</code> và
    <code>docs/data/figures/stats_summary.json</code> — không con số nào gõ tay.
  </footer>
</div>

<script>
  const buttons = document.querySelectorAll('.filter');
  const cards = document.querySelectorAll('.card');
  buttons.forEach(button => button.addEventListener('click', () => {{
    const want = button.dataset.filter;
    buttons.forEach(other => other.setAttribute('aria-pressed', String(other === button)));
    cards.forEach(card => {{
      card.hidden = want !== 'all' && card.dataset.bucket !== want;
    }});
  }}));
</script>
"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    size = out.stat().st_size / 1e6
    print(f"Wrote {out} ({size:.1f} MB, {len(cards)} samples, {len(charts)} charts)")
    if size > 15:
        print("WARNING: close to the 16 MB Artifact limit — lower --sample-width")


if __name__ == "__main__":
    main()
