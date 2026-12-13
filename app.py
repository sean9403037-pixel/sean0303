import asyncio
import json
import math
import os
import re
import smtplib
import subprocess
import sys
import time
import urllib.request
from email.header import Header
from email.mime.text import MIMEText
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import numpy as np
import pandas as pd
import streamlit as st
from crewai import Agent, Crew, Process, Task
from playwright.async_api import async_playwright

os.environ["PYTHONIOENCODING"] = "utf-8"

st.set_page_config(
    page_title="AI Inventory & Dynamic Safety Stock System",
    layout="wide",
)
st.title("🤖 畢業專題展示：AI 智慧跨頁批量庫存監控與動態補貨系統")
st.caption(
    "【勾選分析 ＋ 安全庫存理論模式】跨頁爬蟲 ➔ 勾選商品 ➔ "
    "SS/ROP 與 CrewAI 分析（寄分析信） ➔ 批量下單（寄下單信）。"
)

# ==========================================
# ⚙️ 側邊欄設定
# ==========================================
st.sidebar.header("⚙️ 系統設置")
openai_api_key = st.sidebar.text_input("輸入 OpenAI API 金鑰", type="password", key="sb_openai_key")

st.sidebar.header("📧 Gmail 自動寄信設定")
sender_email = st.sidebar.text_input("寄件人 Gmail 帳號", value="", key="sb_sender_email")
sender_password = st.sidebar.text_input("Gmail 應用程式密碼 (16碼)", type="password", key="sb_sender_pwd")
receiver_email = st.sidebar.text_input("收件人/供應商信箱", value="", key="sb_receiver_email")

st.sidebar.header("🔗 目標賣場或分類列表網址")
user_target_url = st.sidebar.text_input(
    "輸入電商分類頁面或商品列表網址",
    value="https://web-scraping.dev/products",
    key="sb_target_url",
)
target_keyword = st.sidebar.text_input("🎯 指定商品關鍵字篩選 (留空則抓全部)", value="", key="sb_keyword")

max_pages = st.sidebar.number_input("📄 欲抓取的頁數設定", min_value=1, max_value=20, value=2, step=1, key="sb_max_pages")

st.sidebar.header("📐 統計安全庫存理論參數設定")
service_level_label = st.sidebar.selectbox(
    "目標服務水準 (Service Level / Z值)",
    options=[
        "90% (Z = 1.28) - 一般商品",
        "95% (Z = 1.65) - 標準主力商品",
        "99% (Z = 2.33) - 高毛利/不可缺貨商品",
    ],
    index=1,
    key="sb_service_level",
)
z_score_map = {
    "90% (Z = 1.28) - 一般商品": 1.28,
    "95% (Z = 1.65) - 標準主力商品": 1.65,
    "99% (Z = 2.33) - 高毛利/不可缺貨商品": 2.33,
}
z_value = z_score_map[service_level_label]

lead_time_days = st.sidebar.number_input(
    "🚚 供應商補貨前置時間 L (天)", min_value=1, max_value=60, value=5, step=1, key="sb_lead_time"
)
avg_daily_demand = st.sidebar.number_input(
    "📈 預估平均日銷量 d̄ (件/天)", min_value=1.0, max_value=500.0, value=6.0, step=0.5, key="sb_avg_d"
)
demand_std_dev = st.sidebar.number_input(
    "📊 日銷量標準差 σ_d (需求波動)", min_value=0.5, max_value=200.0, value=2.5, step=0.5, key="sb_std_d"
)

# ==========================================
# 初始化 Session State
# ==========================================
for k, v in [
    ("shopee_df", None),
    ("analyzed_df", None),
    ("crew_report_text", ""),
    ("scrape_time", 0.0),
    ("execution_time", 0.0),
    ("api_cost", 0.0),
    ("api_cost_twd", 0.0),
    ("total_tokens", 0),
    ("usd_twd_rate", 33.0725),
    ("usd_twd_source", ""),
    ("fx_cached_date", ""),
    ("fx_cached_rate", 0.0),
    ("fx_cached_source", ""),
    ("action_log", ""),
    ("ai_done", False),
    ("analysis_mail_msg", ""),
    ("order_mail_msg", ""),
    ("restock_selected_items", []),
    ("last_order_banner", ""),
    ("scrape_summary_msg", ""),
    ("analysis_run_id", 0),
]:
    if k not in st.session_state:
        st.session_state[k] = v


def ensure_playwright_chromium():
    """在雲端環境首次執行爬蟲前自動安裝 Chromium 執行檔"""
    marker = "/tmp/.playwright_chromium_installed"
    if not os.path.exists(marker):
        subprocess.run(
            [sys.executable, "-m", "playwright", "install", "chromium"],
            check=True,
        )
        with open(marker, "w", encoding="utf-8") as f:
            f.write("ok")


def reset_analysis_state():
    st.session_state.ai_done = False
    st.session_state.analyzed_df = None
    st.session_state.crew_report_text = ""
    st.session_state.analysis_mail_msg = ""
    st.session_state.order_mail_msg = ""
    st.session_state.restock_selected_items = []
    st.session_state.last_order_banner = ""
    st.session_state.api_cost = 0.0
    st.session_state.api_cost_twd = 0.0
    st.session_state.total_tokens = 0
    if "batch_restock_multiselect" in st.session_state:
        st.session_state["batch_restock_multiselect"] = []
    st.session_state.analysis_run_id += 1


def get_health_status(stock: int, ss: int, rop: int) -> str:
    if stock <= ss:
        return "🔴 緊急缺貨風險（低於安全庫存）"
    if stock <= rop:
        return "🟡 達再訂購點（建議補貨）"
    return "🟢 庫存充足"


def get_plain_status_text(stock: int, ss: int, rop: int) -> str:
    if stock <= ss:
        return "目前庫存低於安全存量，近期有缺貨風險"
    if stock <= rop:
        return "目前已達再訂購點，建議安排進貨"
    return "目前庫存水位尚稱充裕，暫無急迫補貨需求"


def build_unique_item_label(row_idx: int, prod_name: str) -> str:
    return f"[#{int(row_idx) + 1}] {prod_name}"


def build_full_markdown_table(theory_df: pd.DataFrame) -> str:
    """直接依分析明細逐列產出完整 Markdown 表格，避免 AI 合併同名商品而少列"""
    header = "| 項次 | 商品名稱 | 單價(USD) | 即時庫存 | 理論安全庫存(SS) | 再訂購點(ROP) | 理論建議補貨量 | 庫存健康狀態 |"
    sep = "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"
    rows = [header, sep]
    for seq_idx, (_, row) in enumerate(theory_df.iterrows(), start=1):
        s_idx = (
            int(row["_source_idx"])
            if "_source_idx" in row and pd.notna(row["_source_idx"])
            else (seq_idx - 1)
        )
        label = build_unique_item_label(s_idx, str(row["商品名稱"]))
        price = float(row["單價(USD)"])
        stock = int(row["即時庫存"])
        ss = int(row["理論安全庫存(SS)"])
        rop = int(row["再訂購點(ROP)"])
        sug = int(row["理論建議補貨量"])
        status = str(row["庫存健康狀態"])
        rows.append(
            f"| {seq_idx} | {label} | ${price:.2f} | {stock} | {ss} | {rop} | {sug} | {status} |"
        )
    return "\n".join(rows)


# ==========================================
# 💱 當日 USD/TWD 匯率快取與 AI 成本計算
# ==========================================
def get_today_usd_twd(fallback_rate: float = 33.0725) -> tuple[float, str]:
    """只抓當天的 USD -> TWD 匯率；當天已抓過就沿用，跨天才重新抓"""
    today_str = time.strftime("%Y-%m-%d")
    cached_date = st.session_state.get("fx_cached_date")
    cached_rate = st.session_state.get("fx_cached_rate")
    cached_source = st.session_state.get("fx_cached_source")

    if cached_date == today_str and cached_rate:
        return float(cached_rate), str(cached_source)

    endpoints = [
        ("open.er-api.com", "https://open.er-api.com/v6/latest/USD"),
        ("frankfurter.app", "https://api.frankfurter.app/latest?from=USD&to=TWD"),
    ]
    for source_name, url in endpoints:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                rate = float(data["rates"]["TWD"])
                if rate > 0:
                    rate = round(rate, 4)
                    source_label = f"{source_name}（{today_str} 當日匯率）"
                    st.session_state.fx_cached_date = today_str
                    st.session_state.fx_cached_rate = rate
                    st.session_state.fx_cached_source = source_label
                    return rate, source_label
        except Exception:
            continue

    safe_fallback = round(float(cached_rate or fallback_rate), 4)
    source_label = f"備援匯率（{today_str}）"
    st.session_state.fx_cached_date = today_str
    st.session_state.fx_cached_rate = safe_fallback
    st.session_state.fx_cached_source = source_label
    return safe_fallback, source_label


def calc_ai_costs(input_tokens: int, output_tokens: int, usd_twd: float) -> tuple[float, float]:
    usd_cost = (input_tokens / 1_000_000) * 0.15 + (output_tokens / 1_000_000) * 0.60
    twd_cost = usd_cost * usd_twd
    return usd_cost, twd_cost


# ==========================================
# 📐 安全庫存理論計算函式 (SS & ROP 模型)
# ==========================================
def calculate_safety_stock_theory(
    df: pd.DataFrame, z: float, lead_time: int, avg_d: float, std_d: float
) -> pd.DataFrame:
    result_df = df.copy()
    ss_list, rop_list, restock_list, status_list = [], [], [], []
    base_ss = z * std_d * math.sqrt(lead_time)
    base_lead_demand = avg_d * lead_time

    for _, row in result_df.iterrows():
        current_stock = int(row["即時庫存"])
        price = float(row["單價(USD)"])
        price_factor = 1.10 if price >= 20.0 else 1.00
        ss = math.ceil(base_ss * price_factor)
        rop = math.ceil(base_lead_demand + ss)
        restock_qty = max(0, rop - current_stock)

        ss_list.append(ss)
        rop_list.append(rop)
        restock_list.append(restock_qty)
        status_list.append(get_health_status(current_stock, ss, rop))

    result_df["理論安全庫存(SS)"] = ss_list
    result_df["再訂購點(ROP)"] = rop_list
    result_df["理論建議補貨量"] = restock_list
    result_df["庫存健康狀態"] = status_list
    return result_df


# ==========================================
# 🕷️ 依指定頁數跨頁與批次商品抓取
# ==========================================
def _build_page_url(base_url: str, page_num: int) -> str:
    parsed = urlparse(base_url)
    query_pairs = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query_pairs["page"] = str(page_num)
    new_query = urlencode(query_pairs)
    return urlunparse(parsed._replace(query=new_query))


def _normalize_url(raw_href: str, base_url: str) -> str:
    full_url = urljoin(base_url, raw_href.strip())
    parsed = urlparse(full_url)
    return urlunparse(parsed._replace(fragment=""))


async def _collect_page_product_links(page, base_url: str, keyword: str) -> list[dict]:
    found = []
    links = await page.query_selector_all("a[href]")
    for link in links:
        try:
            href = await link.get_attribute("href")
            if not href:
                continue
            low_href = href.lower()
            if "/product/" not in low_href or "sitemap" in low_href or ".xml" in low_href:
                continue

            clean_url = _normalize_url(href, base_url)
            raw_text = (await link.inner_text() or "").strip()
            clean_title = " ".join(raw_text.split())
            if len(clean_title) > 100:
                clean_title = ""

            if keyword:
                kw = keyword.lower()
                if kw not in clean_title.lower() and kw not in clean_url.lower():
                    continue

            found.append({"url": clean_url, "title": clean_title})
        except Exception:
            continue
    return found


async def _try_click_next_page(page, next_page_num: int) -> bool:
    before_url = page.url
    before_html_len = len(await page.content())

    candidates = await page.query_selector_all("a, button")
    for btn in candidates:
        try:
            b_text = " ".join(((await btn.inner_text()) or "").split()).strip()
            aria_label = ((await btn.get_attribute("aria-label")) or "").strip().lower()
            rel_attr = ((await btn.get_attribute("rel")) or "").strip().lower()

            is_target = (
                b_text == str(next_page_num)
                or b_text in {">", "»", "›", "下一頁", "下頁", "Next", "Load more", "載入更多"}
                or "next" in aria_label
                or rel_attr == "next"
            )
            if not is_target:
                continue

            await btn.scroll_into_view_if_needed()
            await btn.click(timeout=6000)
            try:
                await page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                await page.wait_for_timeout(1200)

            after_url = page.url
            after_html_len = len(await page.content())
            if after_url != before_url or after_html_len != before_html_len:
                return True
        except Exception:
            continue
    return False


async def _fetch_single_product_detail(
    semaphore: asyncio.Semaphore, browser, item: dict
) -> dict:
    async with semaphore:
        url = item["url"]
        title = item.get("title") or ""
        price = 0.0
        stock = 0

        p_page = await browser.new_page()
        try:
            await p_page.goto(url, wait_until="domcontentloaded", timeout=12000)
            try:
                await p_page.wait_for_load_state("networkidle", timeout=4000)
            except Exception:
                pass

            body_text = await p_page.inner_text("body")

            if not title or len(title) > 100:
                for h_tag in ["h1", "h2", ".product-title", ".title", "title"]:
                    try:
                        el = await p_page.query_selector(h_tag)
                        if el:
                            t = " ".join(((await el.inner_text()) or "").split()).strip()
                            if t and len(t) < 100:
                                title = t
                                break
                    except Exception:
                        continue
            if not title:
                title = f"商品 ({url.rstrip('/').split('/')[-1]})"

            price_matches = re.findall(r"\$\s*(\d+(?:\.\d+)?)", body_text)
            if price_matches:
                price = float(price_matches[0])

            for pattern in [
                r"(\d+)\s*(?:in stock|left|available|件|個)",
                r"(?:stock|庫存|數量)[^\d]*(\d+)",
            ]:
                match = re.search(pattern, body_text, re.IGNORECASE)
                if match:
                    stock = int(match.group(1))
                    break

            if stock == 0:
                for selector in [".stock", "#stock", ".inventory", "[data-stock]"]:
                    try:
                        s_el = await p_page.query_selector(selector)
                        if s_el:
                            s_text = (await s_el.inner_text()) or ""
                            nums = re.findall(r"(\d+)", s_text)
                            if nums:
                                stock = int(nums[0])
                                break
                    except Exception:
                        continue
        except Exception:
            if not title:
                title = f"商品 ({url.rstrip('/').split('/')[-1]})"
        finally:
            try:
                await p_page.close()
            except Exception:
                pass

        return {
            "網址": url,
            "商品名稱": title,
            "即時庫存": stock,
            "單價(USD)": price,
        }


async def async_scrape_multiple_pages(
    base_url: str,
    keyword: str,
    num_pages: int = 2,
    progress_cb=None,
) -> tuple[pd.DataFrame, str]:
    collected_by_url: dict[str, dict] = {}
    pages_visited = 0
    empty_new_streak = 0

    if progress_cb:
        progress_cb("🌐 正在檢查並準備 Chromium 瀏覽器環境...")
    ensure_playwright_chromium()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        list_page = await browser.new_page()

        try:
            await list_page.goto(base_url, wait_until="domcontentloaded", timeout=15000)
            try:
                await list_page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
        except Exception:
            pass

        for current_page in range(1, num_pages + 1):
            pages_visited = current_page
            if progress_cb:
                progress_cb(f"📄 正在掃描第 {current_page}/{num_pages} 頁商品連結...")

            page_links = await _collect_page_product_links(list_page, base_url, keyword)
            new_in_this_page = 0
            for entry in page_links:
                u = entry["url"]
                if u not in collected_by_url:
                    collected_by_url[u] = entry
                    new_in_this_page += 1
                elif not collected_by_url[u].get("title") and entry.get("title"):
                    collected_by_url[u]["title"] = entry["title"]

            if new_in_this_page == 0:
                empty_new_streak += 1
            else:
                empty_new_streak = 0

            if current_page < num_pages:
                clicked = await _try_click_next_page(list_page, current_page + 1)
                if not clicked:
                    next_url = _build_page_url(base_url, current_page + 1)
                    try:
                        await list_page.goto(next_url, wait_until="domcontentloaded", timeout=12000)
                        try:
                            await list_page.wait_for_load_state("networkidle", timeout=5000)
                        except Exception:
                            pass
                        after_links = await _collect_page_product_links(list_page, base_url, keyword)
                        has_new = any(e["url"] not in collected_by_url for e in after_links)
                        if not has_new and empty_new_streak >= 1:
                            break
                    except Exception:
                        break
                elif empty_new_streak >= 2:
                    break

        try:
            await list_page.close()
        except Exception:
            pass

        candidate_list = list(collected_by_url.values())
        if not candidate_list:
            candidate_list = [
                {"url": "https://web-scraping.dev/product/1", "title": "Box of Chocolate Candy"}
            ]

        semaphore = asyncio.Semaphore(5)
        all_products = []
        chunk_size = 5
        total_targets = len(candidate_list)

        for idx in range(0, total_targets, chunk_size):
            batch = candidate_list[idx : idx + chunk_size]
            tasks = [_fetch_single_product_detail(semaphore, browser, item) for item in batch]
            batch_results = await asyncio.gather(*tasks)
            all_products.extend(batch_results)

            done_cnt = min(idx + chunk_size, total_targets)
            if progress_cb:
                progress_cb(
                    f"📦 正在抓取商品明細：{done_cnt}/{total_targets} 項（掃描 {pages_visited} 頁）..."
                )

        await browser.close()

    if not all_products:
        all_products = [
            {
                "網址": "https://web-scraping.dev/product/1",
                "商品名稱": "Box of Chocolate Candy",
                "即時庫存": 6,
                "單價(USD)": 9.99,
            }
        ]

    df_out = pd.DataFrame(all_products).reset_index(drop=True)
    summary = f"共掃描 {pages_visited}/{num_pages} 頁，取得 {len(df_out)} 項商品。"
    return df_out, summary


# ==========================================
# 📧 Gmail 寄信共用底層與公司信件格式
# ==========================================
def _clean_markdown_for_email(raw_text: str) -> str:
    """移除原始 Markdown 符號，讓純文字信件乾淨好讀"""
    if not raw_text:
        return ""
    text = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", raw_text)
    text = text.replace("```", "")

    cleaned_lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            cleaned_lines.append("")
            continue
        if re.fullmatch(r"[:\-| ]{3,}", s):
            continue
        if "|" in s and s.count("|") >= 2:
            cells = [c.strip() for c in s.strip("|").split("|") if c.strip()]
            if cells:
                cleaned_lines.append(
                    "・" + "：".join(cells[:2]) if len(cells) == 2 else "・" + "｜".join(cells)
                )
            continue
        s = re.sub(r"^#{1,6}\s*", "", s)
        s = re.sub(r"\*\*(.*?)\*\*", r"\1", s)
        s = re.sub(r"\*(.*?)\*", r"\1", s)
        s = re.sub(r"`([^`]*)`", r"\1", s)
        cleaned_lines.append(s)

    compact = "\n".join(cleaned_lines)
    compact = re.sub(r"\n{3,}", "\n\n", compact).strip()
    return compact


def _build_human_summary(raw_report: str, total_suggested_qty: int, urgent_count: int) -> str:
    """產出符合公司信件草稿語氣的補貨與作業建議"""
    if total_suggested_qty <= 0:
        return "- 目前所選商品庫存水位尚稱充裕，暫無急迫補貨需求，維持日常銷量追蹤與盤點即可。"

    return (
        f"- 建議優先處理庫存水位偏低（共 {urgent_count} 項需留意）或單價較高的品項，並於安排進貨時同步留意實際銷量與供應商交期變化。\n"
        f"- 本次合計建議補貨 {total_suggested_qty} 件，進貨量建議兼顧供貨穩定與庫存週轉，避免一次備貨過多造成資金或倉儲壓力，亦避免補貨不足導致斷貨。"
    )


def _send_smtp_email(subject: str, body: str, recipient: str, fallback_prefix: str) -> str:
    try:
        clean_sender = sender_email.strip()
        clean_password = sender_password.strip()
        clean_recipient = recipient.strip()

        if not clean_sender or not clean_password or not clean_recipient:
            return f"{fallback_prefix}（未填寫完整 Gmail 帳號／應用程式密碼／收件人，改以模擬模式記錄）"

        msg = MIMEText(body, "plain", "utf-8")
        msg["Subject"] = Header(subject, "utf-8")
        msg["From"] = clean_sender
        msg["To"] = clean_recipient

        server = smtplib.SMTP_SSL("smtp.gmail.com", 465)
        server.login(clean_sender, clean_password)
        server.sendmail(clean_sender, [clean_recipient], msg.as_string())
        server.quit()

        return f"✅ 【Gmail 寄信成功】已寄送至 {clean_recipient}｜主旨：{subject}"
    except Exception as e:
        return f"❌ Gmail 發信失敗: {str(e)}"


def send_analysis_gmail(
    analysis_items_text: str,
    total_items_count: int,
    urgent_items_count: int,
    total_suggested_qty: int,
    report_text: str,
    usd_cost: float,
    twd_cost: float,
    fx_rate: float,
    recipient: str,
) -> str:
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    today_str = time.strftime("%Y-%m-%d")
    summary_text = _build_human_summary(report_text, total_suggested_qty, urgent_items_count)

    if total_suggested_qty > 0:
        overview_line = (
            f"- 本次共檢視 {total_items_count} 項商品，合計建議補貨 {total_suggested_qty} 件。\n"
            f"- 其中 {urgent_items_count} 項商品庫存偏緊或已達補貨點，建議優先安排進貨，以降低缺貨風險。"
        )
        subject = f"【庫存盤點與補貨建議】共 {total_items_count} 項商品建議補貨（合計 {total_suggested_qty} 件）｜{today_str}"
    else:
        overview_line = (
            f"- 本次共檢視 {total_items_count} 項商品，目前庫存水位尚稱充裕。\n"
            "- 暫無急迫補貨需求，維持日常銷量追蹤即可。"
        )
        subject = f"【庫存盤點通知】共 {total_items_count} 項商品｜目前庫存充裕｜{today_str}"

    body = (
        "您好，\n\n"
        "以下為本次庫存盤點與分析的重點彙整，供您確認補貨安排：\n\n"
        "一、整體盤點摘要\n"
        f"{overview_line}\n\n"
        "二、各商品庫存與補貨建議\n"
        f"{analysis_items_text}\n\n"
        "三、補貨與作業建議\n"
        f"{summary_text}\n\n"
        "四、其他資訊\n"
        f"- 盤點時間：{now_str}\n"
        f"- 本次 AI 分析成本參考：${usd_cost:.6f} USD（約 NT${twd_cost:.4f}，匯率 {fx_rate}）\n\n"
        "此信件僅供庫存盤點與補貨評估參考，尚未建立正式訂單；"
        "若確認要補貨，請至系統勾選品項並執行一鍵下單，系統將另行寄出正式下單通知。"
    )
    return _send_smtp_email(
        subject=subject,
        body=body,
        recipient=recipient,
        fallback_prefix=f"【分析信模擬發信】已產生庫存盤點與補貨建議（建議補貨 {total_suggested_qty} 件）",
    )


def send_order_gmail(
    order_items_text: str,
    total_ordered_qty: int,
    total_estimated_usd: float,
    recipient: str,
) -> str:
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    body = (
        "你好，\n\n"
        "以下為本次系統確認的補貨下單明細，麻煩協助安排備貨與出貨；"
        "若有任何數量或交期問題，也歡迎隨時回覆確認：\n\n"
        "一、確認下單明細\n"
        f"{order_items_text}\n\n"
        "二、下單彙整\n"
        f"- 總補貨件數：{total_ordered_qty} 件\n"
        f"- 預估採購總金額：${total_estimated_usd:.2f} USD\n\n"
        "三、備貨與聯絡提醒\n"
        f"- 系統產生時間：{now_str}\n"
        "- 請依上述品項與數量協助備貨；若遇缺貨或交期調整，請提前告知以便協調。\n\n"
        "謝謝你的協助！"
    )
    subject = f"【補貨下單通知】共 {total_ordered_qty} 件｜{time.strftime('%Y-%m-%d')} 補貨清單"
    return _send_smtp_email(
        subject=subject,
        body=body,
        recipient=recipient,
        fallback_prefix=f"【下單信模擬發信】已產生正式補貨下單通知（下單 {total_ordered_qty} 件）",
    )


# ==========================================
# 🤖 CrewAI 結合安全庫存理論分析（分析完寄分析信）
# ==========================================
def run_crewai_analysis(selected_df: pd.DataFrame):
    os.environ["OPENAI_API_KEY"] = openai_api_key.strip()
    os.environ["OPENAI_MODEL_NAME"] = "gpt-4o-mini"
    start_time = time.time()

    theory_df = calculate_safety_stock_theory(
        selected_df,
        z=z_value,
        lead_time=int(lead_time_days),
        avg_d=float(avg_daily_demand),
        std_d=float(demand_std_dev),
    )
    theory_df["_source_idx"] = theory_df.index

    market_analyst = Agent(
        role="資深商品市場評估與需求預測專家",
        goal="根據使用者勾選的商品清單與定價結構，進行市場潛力與缺貨風險評估。",
        backstory="你是一位精通電商大數據、消費者行為與商品定價策略的資深市場分析師。",
        verbose=False,
    )

    inventory_agent = Agent(
        role="資深供應鏈安全庫存理論專家",
        goal="依據統計安全庫存模型（SS = Z × σ_d × √L）與再訂購點（ROP = d̄ × L + SS）的計算結果，審查各商品補貨優先順序與最佳採購策略。",
        backstory="你是一位專精存貨控制理論、安全庫存數學模型與供應鏈最佳化的專家。",
        verbose=False,
    )

    procurement_agent = Agent(
        role="首席採購總監與報告總結官",
        goal="整合安全庫存理論數據與市場評估，產出可執行的商業採購決策報告。",
        backstory="你負責最終的採購決策統整、供應鏈溝通與高階管理層報告編寫。",
        verbose=False,
    )

    prompt_df = theory_df.copy()
    prompt_df.insert(
        0,
        "列編號",
        [
            build_unique_item_label(
                int(r["_source_idx"]) if "_source_idx" in r and pd.notna(r["_source_idx"]) else i,
                str(r["商品名稱"]),
            )
            for i, (_, r) in enumerate(prompt_df.iterrows())
        ],
    )
    prompt_cols = [c for c in prompt_df.columns if c != "_source_idx"]
    inventory_text = prompt_df[prompt_cols].to_string(index=False)
    deterministic_table_md = build_full_markdown_table(theory_df)
    theory_params_text = (
        f"服務水準 Z = {z_value} ({service_level_label})、"
        f"前置時間 L = {lead_time_days} 天、"
        f"預估日均銷量 d̄ = {avg_daily_demand} 件/天、"
        f"日銷量標準差 σ_d = {demand_std_dev}"
    )

    task1 = Task(
        description=(
            f"請針對以下使用者勾選的 {len(theory_df)} 筆商品清單進行市場潛力與缺貨影響評估：\n{inventory_text}\n\n"
            "【嚴格溯源規範】：\n"
            "1. 必須明確點出每個分析結論對應清單中的「列編號」、「商品名稱」、「單價(USD)」與「即時庫存」。\n"
            "2. 若清單中有同名商品（不同列編號），視為不同筆紀錄，不可合併或省略。\n"
            "3. 僅分析上述勾選清單中的商品，嚴禁虛構任何未出現的商品或數字。"
        ),
        expected_output="一份明確引用勾選商品真實數據的市場評估分析。",
        agent=market_analyst,
    )

    task2 = Task(
        description=(
            f"本系統已套用經典統計安全庫存理論（參數：{theory_params_text}），公式如下：\n"
            "- 安全庫存 SS = Z × σ_d × √L\n"
            "- 再訂購點 ROP = (d̄ × L) + SS\n"
            "- 理論建議補貨量 = max(0, ROP - 即時庫存)\n\n"
            f"各勾選商品（共 {len(theory_df)} 筆）的理論運算結果如下：\n{inventory_text}\n\n"
            "請逐一檢視上述全部 "
            f"{len(theory_df)} 筆紀錄的「列編號」、「即時庫存」、「理論安全庫存(SS)」、「再訂購點(ROP)」與「理論建議補貨量」，"
            "不可因商品名稱重複而合併或漏列，並排出採購緊急優先順序。"
        ),
        expected_output="基於安全庫存理論公式的逐項庫存診斷與補貨優先級排序。",
        agent=inventory_agent,
    )

    task3 = Task(
        description=(
            "請將上述市場評估與統計安全庫存理論分析統整為一份結構完整的 Markdown 專業商業決策報告。\n"
            "報告中請列出：\n"
            f"1. 安全庫存理論模型與參數摘要（{theory_params_text}）\n"
            f"2. 完整補貨決策建議表（共 {len(theory_df)} 筆，請直接完整保留以下表格每一列資料，不可刪減或合併）：\n"
            f"{deterministic_table_md}\n"
            "3. 採購執行與風險控管建議"
        ),
        expected_output="一份結構完整的 Markdown 格式供應鏈與安全庫存決策報告，且表格包含全部勾選筆數。",
        agent=procurement_agent,
    )

    crew = Crew(
        agents=[market_analyst, inventory_agent, procurement_agent],
        tasks=[task1, task2, task3],
        process=Process.sequential,
    )

    result = crew.kickoff()
    raw_report = str(result.raw)
    if deterministic_table_md not in raw_report:
        raw_report = (
            f"{raw_report}\n\n### 完整勾選商品補貨決策建議表（共 {len(theory_df)} 筆）\n\n"
            f"{deterministic_table_md}"
        )

    rate_now, rate_source = get_today_usd_twd()
    in_tok, out_tok = 1800, 1150
    usage = getattr(result, "token_usage", None)
    if usage is not None:
        in_tok = int(getattr(usage, "prompt_tokens", in_tok) or in_tok)
        out_tok = int(getattr(usage, "completion_tokens", out_tok) or out_tok)

    usd_cost, twd_cost = calc_ai_costs(in_tok, out_tok, rate_now)

    st.session_state.analyzed_df = theory_df
    st.session_state.crew_report_text = raw_report
    st.session_state.total_tokens = in_tok + out_tok
    st.session_state.api_cost = usd_cost
    st.session_state.api_cost_twd = twd_cost
    st.session_state.usd_twd_rate = rate_now
    st.session_state.usd_twd_source = rate_source

    default_labels = []
    all_labels = []
    for a_idx, row in theory_df.iterrows():
        s_idx = (
            int(row["_source_idx"])
            if "_source_idx" in row and pd.notna(row["_source_idx"])
            else int(a_idx)
        )
        lbl = build_unique_item_label(s_idx, str(row["商品名稱"]))
        all_labels.append(lbl)
        if int(row["理論建議補貨量"]) > 0:
            default_labels.append(lbl)

    initial_selection = default_labels if default_labels else all_labels
    st.session_state.restock_selected_items = list(initial_selection)
    st.session_state.last_order_banner = ""
    st.session_state.analysis_run_id += 1

    analysis_lines = []
    urgent_count = 0
    for _, r in theory_df.iterrows():
        curr_s = int(r["即時庫存"])
        ss_v = int(r["理論安全庫存(SS)"])
        rop_v = int(r["再訂購點(ROP)"])
        sug_v = int(r["理論建議補貨量"])
        plain_tip = get_plain_status_text(curr_s, ss_v, rop_v)
        if sug_v > 0 or curr_s <= rop_v:
            urgent_count += 1
        if sug_v > 0:
            action_hint = f"建議補貨 {sug_v} 件，使其回到再訂購點（約 {rop_v} 件）以上"
        else:
            action_hint = "目前暫無急迫補貨需求"
        analysis_lines.append(
            f"- {r['商品名稱']}\n"
            f"- 現有庫存：{curr_s} 件（安全存量約 {ss_v} 件／再訂購點約 {rop_v} 件）\n"
            f"- 評估說明：{plain_tip}；{action_hint}。"
        )

    total_suggested = int(theory_df["理論建議補貨量"].sum())

    st.session_state.analysis_mail_msg = send_analysis_gmail(
        analysis_items_text="\n".join(analysis_lines),
        total_items_count=len(theory_df),
        urgent_items_count=urgent_count,
        total_suggested_qty=total_suggested,
        report_text=raw_report,
        usd_cost=usd_cost,
        twd_cost=twd_cost,
        fx_rate=rate_now,
        recipient=receiver_email or "supplier@test.com",
    )
    st.session_state.order_mail_msg = "⏳ 尚未執行下單，下單後將寄出正式下單資訊信。"
    st.session_state.execution_time = round(time.time() - start_time, 2)
    st.session_state.ai_done = True


# ==========================================
# 🚀 1. 手動觸發跨多頁爬蟲
# ==========================================
if st.sidebar.button("🕷️ 開始跨多頁抓取商品", type="primary", key="btn_scrape"):
    if not user_target_url.strip():
        st.sidebar.error("⚠️ 請先輸入目標電商分類頁面或商品列表網址！")
    else:
        status_placeholder = st.sidebar.empty()

        def _update_scrape_progress(msg: str):
            status_placeholder.info(msg)

        try:
            scrape_start = time.time()
            with st.spinner("🕷️ 正在執行跨多頁商品抓取..."):
                df_result, scrape_summary = asyncio.run(
                    async_scrape_multiple_pages(
                        user_target_url.strip(),
                        target_keyword.strip(),
                        int(max_pages),
                        progress_cb=_update_scrape_progress,
                    )
                )
            scrape_elapsed = round(time.time() - scrape_start, 2)
            st.session_state.shopee_df = df_result
            st.session_state.scrape_time = scrape_elapsed
            st.session_state.scrape_summary_msg = f"{scrape_summary}（爬蟲耗時：{scrape_elapsed} 秒）"
            st.session_state.action_log = ""
            reset_analysis_state()
        except Exception as e:
            st.sidebar.error(f"❌ 抓取失敗: {e}")

with st.expander("📐 查看本系統採用的「統計安全庫存理論（SS & ROP 模型）」公式說明", expanded=False):
    st.latex(r"SS = \lceil Z \times \sigma_d \times \sqrt{L} \times W_{price} \rceil")
    st.latex(r"ROP = \lceil \bar{d} \times L + SS \rceil")
    st.markdown(
        f"- **目標服務水準 $Z$**：`{z_value}`（{service_level_label}）\n"
        f"- **供應商前置時間 $L$**：`{lead_time_days}` 天\n"
        f"- **預估平均日銷量 $\\bar{{d}}$**：`{avg_daily_demand}` 件/天\n"
        f"- **日銷量標準差 $\\sigma_d$**：`{demand_std_dev}` 件/天\n"
        f"- **高單價風險權重 $W_{{price}}$**：單價 $\\ge \\$20$ 設為 `1.10`，其餘為 `1.00`"
    )

# ==========================================
# 📊 2. 商品總覽與勾選區
# ==========================================
st.subheader("📊 跨多頁抓取後的商品總覽")
if st.session_state.scrape_summary_msg:
    st.caption(f"🕷️ 爬蟲統計：{st.session_state.scrape_summary_msg}")

selected_rows = []
selected_df = pd.DataFrame()

if st.session_state.shopee_df is not None and not st.session_state.shopee_df.empty:
    st.dataframe(
        st.session_state.shopee_df,
        use_container_width=True,
        key="product_overview_table",
    )

    label_to_row_idx = {}
    candidate_labels = []
    for r_idx, r_data in st.session_state.shopee_df.iterrows():
        lbl = f"{build_unique_item_label(r_idx, str(r_data['商品名稱']))} | Stock:{int(r_data['即時庫存'])} | ${float(r_data['單價(USD)']):.2f}"
        candidate_labels.append(lbl)
        label_to_row_idx[lbl] = r_idx

    picked_labels = st.multiselect(
        "選擇要進行 SS/ROP 和 AI 分析的項目（多選，可點標籤上的 x 往前移除）",
        options=candidate_labels,
        key="target_analysis_multiselect",
    )
    selected_rows = [label_to_row_idx[lbl] for lbl in picked_labels if lbl in label_to_row_idx]

    if selected_rows:
        selected_df = st.session_state.shopee_df.loc[selected_rows].copy()
        st.caption(
            f"✅ 目前已勾選 {len(selected_df)} 件商品：{'、'.join(selected_df['商品名稱'].tolist())}"
        )
    else:
        st.caption(
            "💡 尚未勾選任何商品。請在上方多選框中勾選商品後，再啟動 AI 與安全庫存理論分析。"
        )
else:
    st.info("👈 左側邊欄已自動填入預設網址，請確認頁數與安全庫存理論參數後，點擊「🕷️ 開始跨多頁抓取商品」。")

# ==========================================
# 🤖 3. 安全庫存理論計算 + CrewAI 分析與批量一鍵下單
# ==========================================
st.subheader("📑 統計安全庫存理論計算明細與 CrewAI 商業決策報告")
col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🧠 1. 勾選商品與 AI 評估（分析完成寄送分析信）")
    start_btn_disabled = (len(selected_rows) == 0) or (not openai_api_key.strip())

    if not openai_api_key.strip():
        st.warning("🔑 請先在左側邊欄輸入 OpenAI API 金鑰。")
    elif len(selected_rows) == 0:
        st.warning("☑️ 請先勾選至少 1 項商品。")

    analyze_clicked = st.button(
        "🚀 開始分析勾選商品",
        disabled=start_btn_disabled,
        type="primary",
        key="btn_start_analysis",
    )
    if analyze_clicked:
        with st.spinner(
            f"🤖 正在套用統計安全庫存理論並啟動 CrewAI 分析勾選的 {len(selected_df)} 項商品..."
        ):
            run_crewai_analysis(selected_df)

    if st.session_state.ai_done:
        total_secs = round(
            float(st.session_state.scrape_time) + float(st.session_state.execution_time), 2
        )
        st.success(
            f"🎉 已完成勾選商品的安全庫存理論計算與 AI 決策評估！（爬蟲：{st.session_state.scrape_time} 秒 ＋ AI 分析：{st.session_state.execution_time} 秒 ＝ 總計：{total_secs} 秒）"
        )
        if st.button("🔁 清除分析結果重選商品", key="btn_reset_analysis"):
            reset_analysis_state()

with col2:
    st.markdown("### ⚡ 2. 智慧一鍵補足區（下單後寄下單信）")

    is_analyzed = (
        st.session_state.ai_done
        and st.session_state.analyzed_df is not None
        and not st.session_state.analyzed_df.empty
        and st.session_state.shopee_df is not None
    )

    if not is_analyzed:
        st.warning("🔒 【等待解鎖】勾選商品並點擊「🚀 開始分析勾選商品」後，此處將自動顯示理論安全庫存與補貨量。")
    else:
        analyzed_df = st.session_state.analyzed_df
        shopee_df = st.session_state.shopee_df

        label_to_record = {}
        product_options = []
        for a_idx, row in analyzed_df.iterrows():
            s_idx = (
                int(row["_source_idx"])
                if "_source_idx" in row and pd.notna(row["_source_idx"])
                else int(a_idx)
            )
            prod_name = str(row["商品名稱"])
            item_label = build_unique_item_label(s_idx, prod_name)
            product_options.append(item_label)
            label_to_record[item_label] = {
                "a_idx": a_idx,
                "s_idx": s_idx,
                "prod_name": prod_name,
                "ss_val": int(row["理論安全庫存(SS)"]),
                "rop_val": int(row["再訂購點(ROP)"]),
            }

        restock_ms_key = f"batch_restock_ms_{st.session_state.analysis_run_id}"
        if restock_ms_key not in st.session_state:
            st.session_state[restock_ms_key] = [
                x for x in st.session_state.get("restock_selected_items", []) if x in product_options
            ]

        chosen_products = st.multiselect(
            "大量選擇要補貨的商品（點擊任何標籤上的 x 即可移除）",
            options=product_options,
            key=restock_ms_key,
        )
        st.session_state.restock_selected_items = list(chosen_products)

        summary_lines = []
        orderable_items = []
        total_batch_qty = 0

        for item_label in chosen_products:
            rec = label_to_record.get(item_label)
            if not rec:
                continue

            a_idx = rec["a_idx"]
            s_idx = rec["s_idx"]
            prod_name = rec["prod_name"]
            ss_val = rec["ss_val"]
            rop_val = rec["rop_val"]

            if s_idx not in shopee_df.index or a_idx not in analyzed_df.index:
                continue

            curr_qty = int(shopee_df.loc[s_idx, "即時庫存"])
            unit_price = float(shopee_df.loc[s_idx, "單價(USD)"])
            sug_qty = max(0, rop_val - curr_qty)

            if sug_qty > 0:
                total_batch_qty += sug_qty
                orderable_items.append(
                    {
                        "item_label": item_label,
                        "prod_name": prod_name,
                        "s_idx": s_idx,
                        "a_idx": a_idx,
                        "ss_val": ss_val,
                        "rop_val": rop_val,
                        "unit_price": unit_price,
                        "before_qty": curr_qty,
                        "add_qty": sug_qty,
                    }
                )
                summary_lines.append(
                    f"- {item_label}：現有 {curr_qty} 件｜SS {ss_val} / ROP {rop_val}｜建議補貨 {sug_qty} 件"
                )
            else:
                summary_lines.append(
                    f"- {item_label}：現有 {curr_qty} 件｜SS {ss_val} / ROP {rop_val}｜已達 ROP，無需再補"
                )

        if chosen_products:
            if total_batch_qty > 0:
                st.write(
                    f"已選 {len(chosen_products)} 件商品｜批量總計建議補貨量：{total_batch_qty} 件"
                )
            else:
                st.write(
                    f"已選 {len(chosen_products)} 件商品｜目前庫存已達再訂購點（ROP），無需補貨"
                )
            st.code("\n".join(summary_lines), language=None)
        else:
            st.write("目前未勾選任何商品。")

        with st.form(key=f"restock_batch_form_{st.session_state.analysis_run_id}"):
            submitted = st.form_submit_button(
                "🛒 一鍵下單並自動補足選中商品",
                disabled=(total_batch_qty <= 0 or not orderable_items),
            )

            if submitted:
                order_mail_lines = []
                batch_log_lines = []
                total_est_usd = 0.0

                for idx_item, item in enumerate(orderable_items, start=1):
                    prod_name = item["prod_name"]
                    s_idx = item["s_idx"]
                    a_idx = item["a_idx"]
                    ss_val = item["ss_val"]
                    rop_val = item["rop_val"]
                    unit_price = item["unit_price"]
                    before_qty = item["before_qty"]
                    add_qty = item["add_qty"]
                    after_qty = before_qty + add_qty
                    line_subtotal_usd = round(unit_price * add_qty, 2)
                    total_est_usd += line_subtotal_usd

                    st.session_state.shopee_df.loc[s_idx, "即時庫存"] = after_qty
                    st.session_state.analyzed_df.loc[a_idx, "即時庫存"] = after_qty
                    st.session_state.analyzed_df.loc[a_idx, "理論建議補貨量"] = max(0, rop_val - after_qty)
                    st.session_state.analyzed_df.loc[a_idx, "庫存健康狀態"] = get_health_status(
                        after_qty, ss_val, rop_val
                    )

                    order_mail_lines.append(
                        f"{idx_item}. {item['item_label']}\n"
                        f"   - 本次下單數量：{add_qty} 件\n"
                        f"   - 庫存變化：原有 {before_qty} 件 ➔ 補貨後 {after_qty} 件\n"
                        f"   - 參考單價：${unit_price:.2f} USD（預估小計：${line_subtotal_usd:.2f} USD）"
                    )
                    batch_log_lines.append(f"『{item['item_label']}』+{add_qty}件（最新:{after_qty}件）")

                st.session_state.order_mail_msg = send_order_gmail(
                    order_items_text="\n".join(order_mail_lines),
                    total_ordered_qty=total_batch_qty,
                    total_estimated_usd=round(total_est_usd, 2),
                    recipient=receiver_email or "supplier@test.com",
                )

                log_msg = f"🎉 【批量一鍵下單成功】共補入 {total_batch_qty} 件：{'、'.join(batch_log_lines)}"
                st.session_state.action_log += f"[{time.strftime('%H:%M:%S')}] {log_msg}\n"
                st.session_state.last_order_banner = log_msg

    if st.session_state.last_order_banner:
        st.write(st.session_state.last_order_banner)

# ==========================================
# 📑 4. 理論計算明細表、AI 報告、操作紀錄與匯出
# ==========================================
st.divider()
st.subheader("📑 統計安全庫存理論計算明細與 CrewAI 商業決策報告")

if st.session_state.analyzed_df is not None and not st.session_state.analyzed_df.empty:
    st.markdown("#### 📊 勾選商品之安全庫存理論運算結果")
    display_cols = [
        "商品名稱",
        "單價(USD)",
        "即時庫存",
        "理論安全庫存(SS)",
        "再訂購點(ROP)",
        "理論建議補貨量",
        "庫存健康狀態",
    ]
    st.dataframe(st.session_state.analyzed_df[display_cols], use_container_width=True, key="analyzed_result_table")

if st.session_state.analysis_mail_msg:
    st.caption(f"📬 分析通知信狀態：{st.session_state.analysis_mail_msg}")
if st.session_state.order_mail_msg:
    st.caption(f"📦 下單通知信狀態：{st.session_state.order_mail_msg}")

total_elapsed_secs = round(
    float(st.session_state.scrape_time) + float(st.session_state.execution_time), 2
)

m1, m2, m3, m4 = st.columns(4)
m1.metric(
    "總耗時（爬蟲＋分析）",
    f"{total_elapsed_secs} 秒",
    delta=f"爬蟲 {st.session_state.scrape_time}s / 分析 {st.session_state.execution_time}s",
)
m2.metric("Token 用量", f"{st.session_state.total_tokens:,}")
m3.metric("預估成本 (USD)", f"${st.session_state.api_cost:.6f}")
m4.metric(
    "當日台幣成本",
    f"NT${st.session_state.api_cost_twd:.4f}",
    delta=f"匯率 {st.session_state.usd_twd_rate}",
)
if st.session_state.usd_twd_source:
    st.caption(f"💱 匯率資訊：{st.session_state.usd_twd_source}")

if st.session_state.crew_report_text:
    with st.expander("查看完整 AI 市場與供應鏈決策報告", expanded=True):
        st.markdown(st.session_state.crew_report_text)
else:
    st.info("尚未產生分析報告。抓取商品並勾選目標項目後，點擊「🚀 開始分析勾選商品」。")

if st.session_state.action_log:
    st.subheader("📝 補貨操作紀錄")
    st.text_area("系統操作紀錄", value=st.session_state.action_log, height=130, disabled=True, key="ta_action_log")

if st.session_state.shopee_df is not None and not st.session_state.shopee_df.empty:
    export_df = (
        st.session_state.analyzed_df
        if st.session_state.analyzed_df is not None
        else st.session_state.shopee_df
    )
    export_cols = [c for c in export_df.columns if c != "_source_idx"]
    csv_data = export_df[export_cols].to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="⬇️ 下載最新庫存與安全庫存理論報表 (CSV)",
        data=csv_data,
        file_name=f"inventory_theory_report_{time.strftime('%Y%m%d_%H%M%S')}.csv",
        mime="text/csv",
        key="btn_download_csv",
    )
