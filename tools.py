import streamlit as st


def emi(amount, yearly_rate, months):
    r = yearly_rate / 1200
    return amount * r * (1 + r) ** months / ((1 + r) ** months - 1)


def sip(monthly, yearly_rate, months):
    r = yearly_rate / 1200
    return monthly * ((1 + r) ** months - 1) / r * (1 + r)


def calculators():
    st.subheader("🧮 Financial calculators")
    kind = st.selectbox("Calculator", ["SIP", "Loan EMI", "Compound interest"])
    label = {"SIP": "Monthly investment (₹)", "Loan EMI": "Loan amount (₹)",
             "Compound interest": "Amount invested (₹)"}[kind]
    amount = st.number_input(label, 100, 100_000_000, 5000 if kind == "SIP" else 500000)
    rate = st.number_input("Yearly rate (%)", 0.1, 50.0, 10.0)
    years = st.slider("Years", 1, 30, 5)

    if kind == "SIP":
        value = sip(amount, rate, years * 12)
        st.metric("Estimated value", f"₹{value:,.0f}")
        st.write(f"You invest ₹{amount * years * 12:,.0f}. Returns are assumed, not guaranteed.")
    elif kind == "Loan EMI":
        payment = emi(amount, rate, years * 12)
        st.metric("Monthly EMI", f"₹{payment:,.0f}")
        st.write(f"Total interest: ₹{payment * years * 12 - amount:,.0f}")
    else:
        st.metric("Value with yearly compounding", f"₹{amount * (1 + rate / 100) ** years:,.0f}")