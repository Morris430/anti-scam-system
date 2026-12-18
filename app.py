"""結合群眾智慧與大型語言模型之社群防詐騙預警與信任評估系統 — Streamlit 展示介面。"""

from typing import Optional

import streamlit as st

import config
from src.database import DatabaseManager
from src.demo_helpers import (
    DEMO_PERSONAS,
    ensure_demo_personas,
    seed_demo_data_if_empty,
    submit_persona_feedback,
)
from src.image_ocr import extract_text_from_image
from src.module_a import VectorRetrieverProtocol
from src.module_c import DecisionFusionModule
from src.schemas import AssessmentResult, ReportLabel, RiskLevel

st.set_page_config(
    page_title="社群防詐騙預警與信任評估系統",
    page_icon="🛡️",
    layout="wide",
)


def _load_vector_store() -> Optional[VectorRetrieverProtocol]:
    """嘗試載入 ChromaDB 向量庫；若未安裝或初始化失敗則回傳 None。"""
    try:
        from src.vector_store import ScamCaseVectorStore

        return ScamCaseVectorStore()
    except Exception:
        return None


def _get_pipeline(db: DatabaseManager) -> DecisionFusionModule:
    vector_store = _load_vector_store()
    return DecisionFusionModule(db=db, vector_store=vector_store)


def _render_risk_banner(result: AssessmentResult) -> None:
    """依風險等級顯示醒目提示橫幅。"""
    if result.risk_level == RiskLevel.HIGH_RISK:
        st.error(f"🔴 風險判定：{result.risk_level.value}（綜合風險分數 {result.risk_score:.2f}）")
    elif result.risk_level == RiskLevel.SUSPICIOUS:
        st.warning(f"🟡 風險判定：{result.risk_level.value}（綜合風險分數 {result.risk_score:.2f}）")
    else:
        st.success(f"🟢 風險判定：{result.risk_level.value}（綜合風險分數 {result.risk_score:.2f}）")


def main() -> None:
    config.ensure_directories()
    db = DatabaseManager()
    ensure_demo_personas(db)
    seed_demo_data_if_empty(db)

    # ------------------------------------------------------------------
    # 左側邊欄：角色切換模擬器 (Persona Switcher) & 系統設定
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("🎭 角色切換模擬器")
        st.caption("模擬不同社群信任權重（W_i）身分進行查詢與回饋，觀察 Pending Pool 閘門行為。")

        persona_labels = [p.display_name for p in DEMO_PERSONAS]
        selected_idx = st.selectbox(
            "選擇目前操作身分",
            options=list(range(len(DEMO_PERSONAS))),
            format_func=lambda idx: persona_labels[idx],
        )
        current_persona = DEMO_PERSONAS[selected_idx]
        current_node = db.get_user_node(current_persona.user_id)

        if current_node is not None:
            st.info(
                f"**帳號 ID**：`{current_node.user_id}`\n\n"
                f"**靜態信譽 $S_{{static}}$**：`{current_node.static_trust:.2f}`\n\n"
                f"**動態準確率 $S_{{dynamic}}$**：`{current_node.dynamic_accuracy:.2f}`\n\n"
                f"**綜合信任權重 $W_i$**：`{current_node.trust_weight:.2f}`\n\n"
                f"**活躍看板**：`{', '.join(current_node.active_boards) or '無（訪客）'}`"
            )
        st.caption(current_persona.description)

        st.divider()
        st.header("⚙️ 評估引擎設定")
        has_api_key = bool(config.LLM_API_KEY)
        use_llm = st.checkbox(
            "啟用 LLM 深度語意推論",
            value=has_api_key,
            disabled=not has_api_key,
            help="需於 .env 設定 LLM_API_KEY；未設定時自動使用話術規則與 RAG 降級模式。",
        )
        if not has_api_key:
            st.caption("目前未偵測到 `LLM_API_KEY`，將以離線規則＋RAG 模式運行。")

    # ------------------------------------------------------------------
    # 主畫面：查詢區、風險儀表板、Pending Pool 回饋與相似案例
    # ------------------------------------------------------------------
    st.title("🛡️ 社群防詐騙預警與信任評估系統")
    st.markdown(
        "結合 **LLM 語意與 RAG 案例檢索（模組 A）** × **抗女巫網路科學信任評估（模組 B）**，"
        "提供可解釋的雙引擎防詐預警。"
    )

    # 快速測試範例按鈕
    st.caption("快速填入測試範例：")
    ex_col1, ex_col2, ex_col3 = st.columns(3)
    if ex_col1.button("📈 假投資飆股（Zero-day 話術）", use_container_width=True):
        st.session_state["query_input"] = (
            "老師帶單保證獲利！限時名額請點 https://vip-alpha99.tw 或加專員 LINE: alpha_invest99，穩賺不賠！"
        )
    if ex_col2.button("📦 165 黑名單釣魚簡訊", use_container_width=True):
        st.session_state["query_input"] = (
            "【郵局通知】您的包裹地址有誤將退回，請立即點擊 bit.ly/post-verify-tw 驗證並輸入卡號。"
        )
    if ex_col3.button("🍜 正常網購／生活對話", use_container_width=True):
        st.session_state["query_input"] = (
            "請問這件外套還有 M 號嗎？有的話我直接在賣場下單，謝謝！"
        )

    query_text = st.text_area(
        "請貼上可疑簡訊、網址、LINE ID 或對話內容：",
        key="query_input",
        height=110,
        placeholder="例如：恭喜中獎，請點 bit.ly/xyz 或加專員 LINE: scam123",
    )

    uploaded_image = st.file_uploader(
        "📷 或上傳可疑簡訊／對話／網頁截圖（支援 PNG、JPG、WEBP）",
        type=["png", "jpg", "jpeg", "webp"],
        help="系統將自動透過多模態模型辨識截圖內文字、網址與 LINE ID，並送入雙引擎進行風險評估。",
    )
    if uploaded_image is not None:
        st.image(uploaded_image, caption=f"已上傳截圖：{uploaded_image.name}", width=420)

    if st.button("🔍 立即進行風險評估", type="primary"):
        combined_parts = []
        if query_text.strip():
            combined_parts.append(query_text.strip())

        ocr_text = None
        if uploaded_image is not None:
            with st.spinner("正在辨識截圖中的文字與可疑實體..."):
                mime_type = uploaded_image.type or "image/png"
                ok, ocr_result = extract_text_from_image(
                    uploaded_image.getvalue(), mime_type=mime_type
                )
            if ok:
                ocr_text = ocr_result
                combined_parts.append(ocr_result)
            else:
                st.warning(ocr_result)

        combined_query = "\n".join(combined_parts).strip()
        if not combined_query:
            st.warning("請輸入要評估的文字，或上傳清晰的可疑截圖。")
        else:
            pipeline = _get_pipeline(db)
            st.session_state["last_result"] = pipeline.assess(
                combined_query, use_llm=use_llm
            )
            st.session_state["last_ocr_text"] = ocr_text
            st.session_state["feedback_msg"] = None

    # 顯示評估結果
    result: Optional[AssessmentResult] = st.session_state.get("last_result")
    if result is not None:
        st.divider()
        _render_risk_banner(result)

        if st.session_state.get("last_ocr_text"):
            with st.expander("🖼️ 截圖辨識擷取文字（已併入分析）", expanded=False):
                st.text(st.session_state["last_ocr_text"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("最終風險分數 R_final", f"{result.risk_score:.2f}")
        m2.metric("AI 語意分數 R_AI", f"{result.ai_risk_score:.2f}")
        m3.metric("群眾信任分數 R_Crowd", f"{result.crowd_risk_score:.2f}")
        m4.metric(
            "群眾權重 β",
            f"{result.beta:.2f}",
            delta=f"W_total={result.w_total:.2f}",
        )

        # 前置層實體萃取與話術拆解
        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("🔎 前置層實體萃取結果")
            pairs = result.extracted_entities.to_entity_pairs()
            if pairs:
                for etype, val in pairs:
                    st.markdown(f"- **{etype.value}**：`{val}`")
            else:
                st.caption("未偵測到結構化實體（URL / LINE ID / 電話 / 銀行帳號）。")

        with col_right:
            st.subheader("🧠 命中詐騙心理話術")
            if result.matched_tactics:
                for tactic in result.matched_tactics:
                    st.markdown(f"- ⚠️ {tactic}")
            else:
                st.caption("未偵測到明顯高風險心理話術。")

        # 白話文風險解釋
        st.subheader("📝 綜合風險白話文解釋")
        st.text_area(
            "解釋摘要",
            value=result.explanation,
            height=130,
            disabled=True,
            label_visibility="collapsed",
        )

        # Pending Pool 安全回饋閉環操作
        st.subheader("🛡️ 社群回饋與 Pending Pool 安全閘門")
        entity_pairs = result.extracted_entities.to_entity_pairs()
        if not entity_pairs:
            st.caption("此查詢未包含結構化實體（網址 / LINE ID / 電話 / 帳號），無法對特定實體送出社群評價。")
        else:
            target_options = [f"{et.value}: {ev}" for et, ev in entity_pairs]
            selected_entity_idx = st.selectbox(
                "選擇要回報的目標實體",
                options=list(range(len(entity_pairs))),
                format_func=lambda i: target_options[i],
            )
            target_type, target_val = entity_pairs[selected_entity_idx]

            fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 2])
            if fb_col1.button("🚨 確認詐騙", use_container_width=True):
                _, msg = submit_persona_feedback(
                    db=db,
                    user_id=current_persona.user_id,
                    entity_type=target_type,
                    entity_value=target_val,
                    narrative=result.extracted_entities.narrative,
                    label=ReportLabel.SCAM,
                )
                st.session_state["feedback_msg"] = msg

            if fb_col2.button("✅ 這是誤判（安全）", use_container_width=True):
                _, msg = submit_persona_feedback(
                    db=db,
                    user_id=current_persona.user_id,
                    entity_type=target_type,
                    entity_value=target_val,
                    narrative=result.extracted_entities.narrative,
                    label=ReportLabel.SAFE,
                )
                st.session_state["feedback_msg"] = msg

            if fb_col3.button("🔄 依最新社群評價重新評估", use_container_width=True):
                pipeline = _get_pipeline(db)
                st.session_state["last_result"] = pipeline.assess(
                    result.query, use_llm=use_llm
                )
                st.rerun()

            if st.session_state.get("feedback_msg"):
                st.info(st.session_state["feedback_msg"])

        # 相似歷史防詐案例清單 (Threads Ranking)
        st.subheader("📚 相似歷史防詐案例（Threads Ranking）")
        if not result.similar_cases:
            st.caption("目前未檢索到相關歷史案例（請確認是否已匯入案例或啟用 ChromaDB）。")
        else:
            for idx, case in enumerate(result.similar_cases, start=1):
                with st.expander(
                    f"#{idx} [{case.scam_type or '一般案例'}] {case.title}（來源：{case.source}）"
                ):
                    st.write(case.content)


if __name__ == "__main__":
    main()
