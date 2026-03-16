
import numpy as np
import plotly.graph_objects as go 
from scipy.signal import argrelextrema
from sympy import sympify, lambdify, symbols
import streamlit as st


st.set_page_config(page_title="Curve Simulator", layout="centered")

st.markdown("""
    <style>
        .stApp { background-color: #0a0a2e; }
        h1 { color: #00ffff; font-family: Courier; text-align: center; }
        p { color: #ffffff; font-family: Courier; }
        .stTextInput > div > div > input {
            background-color: #0d0d3b;
            color: #00ffff;
            font-family: Courier;
            border: 1px solid #00ffff;
        }
        .stButton > button {
            background-color: #ff2079;
            color: white;
            font-family: Courier;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

st.title("GRAPHIFY")
st.write("Enter a mathematical equation using x as the variable.")

equation = st.text_input("Equation", placeholder="e.g. x**3 - 3*x + 1")

x = symbols('x')

if equation:
    try:
        expr = sympify(equation)
        f = lambdify(x, expr, 'numpy')

        x_vals = np.linspace(-10, 10, 1000)
        y_vals = f(x_vals)

        local_max_idx = argrelextrema(y_vals, np.greater, order=5)[0]
        local_min_idx = argrelextrema(y_vals, np.less, order=5)[0]
        global_max_idx = np.argmax(y_vals)
        global_min_idx = np.argmin(y_vals)

        z_vals = np.zeros(len(x_vals))

        fig = go.Figure()

        fig.add_trace(go.Scatter3d(
            x=x_vals, y=y_vals, z=z_vals,
            mode='lines',
            line=dict(color='#00ffff', width=3),
            name='Curve'
        ))

        fig.add_trace(go.Scatter3d(
            x=x_vals[local_min_idx], y=y_vals[local_min_idx], z=z_vals[local_min_idx],
            mode='markers',
            marker=dict(color='#ff2079', size=6),
            name='Local Minima'
        ))

        fig.add_trace(go.Scatter3d(
            x=x_vals[local_max_idx], y=y_vals[local_max_idx], z=z_vals[local_max_idx],
            mode='markers',
            marker=dict(color='#f5a623', size=6),
            name='Local Maxima'
        ))

        fig.add_trace(go.Scatter3d(
            x=[x_vals[global_min_idx]], y=[y_vals[global_min_idx]], z=[0],
            mode='markers',
            marker=dict(color='#ff0000', size=9, symbol='diamond'),
            name='Global Minimum'
        ))

        fig.add_trace(go.Scatter3d(
            x=[x_vals[global_max_idx]], y=[y_vals[global_max_idx]], z=[0],
            mode='markers',
            marker=dict(color='#00ff00', size=9, symbol='diamond'),
            name='Global Maximum'
        ))

        st.plotly_chart(fig, use_container_width=True)

    except Exception as e:
        st.error(f"Invalid equation! Error: {e}")