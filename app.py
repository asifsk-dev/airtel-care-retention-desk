import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer, build_store, load_articles, load_choice


@st.cache_resource
def get_store() -> tuple:
    choice = load_choice()
    store = build_store(load_articles(), choice["strategy"])
    return store, choice


st.title("Care desk assistant")

store, choice = get_store()
st.caption(
    f"Answers only from the help-centre articles "
    f"({choice['strategy']} chunks, k={choice['k']}, threshold {choice['threshold']})."
)

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        outcome = answer(store, question, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)

    st.session_state.history.append({"question": question, "outcome": outcome})

st.sidebar.header("History")
for item in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {item['question']}  \n**A:** {item['outcome']}")
    st.sidebar.divider()
