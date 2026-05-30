import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    StackingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

st.set_page_config(
    page_title="Stacking Regressor",
    layout="wide"
)

st.title("Stacking Regressor with Hyperparameter Tuning")

uploaded_file = st.file_uploader(
    "Upload CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.subheader("Dataset")
    st.dataframe(df.head())

    st.subheader("Dataset Shape")
    st.write(df.shape)

    st.subheader("Missing Values")
    st.write(df.isnull().sum())

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    target_column = st.selectbox(
        "Select Target Column",
        numeric_columns
    )

    feature_columns = st.multiselect(
        "Select Feature Columns",
        [col for col in numeric_columns if col != target_column],
        default=[
            col for col in numeric_columns
            if col != target_column
        ][:1]
    )

    st.sidebar.header("Hyperparameter Tuning")

    n_estimators = st.sidebar.slider(
        "Random Forest Trees",
        10,
        200,
        100
    )

    max_depth = st.sidebar.slider(
        "Max Depth",
        1,
        20,
        5
    )

    test_size = st.sidebar.slider(
        "Test Size",
        0.1,
        0.5,
        0.2
    )

    if len(feature_columns) > 0:

        X = df[feature_columns]
        y = df[target_column]

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y,
            test_size=test_size,
            random_state=42
        )

        base_models = [
            (
                "lr",
                LinearRegression()
            ),
            (
                "dt",
                DecisionTreeRegressor()
            ),
            (
                "rf",
                RandomForestRegressor(
                    random_state=42
                )
            )
        ]

        param_grid = {
            "rf__n_estimators": [
                n_estimators,
                n_estimators + 50
            ],
            "rf__max_depth": [
                max_depth,
                max_depth + 2
            ]
        }

        rf_grid = GridSearchCV(
            RandomForestRegressor(
                random_state=42
            ),
            {
                "n_estimators":[
                    n_estimators,
                    n_estimators + 50
                ],
                "max_depth":[
                    max_depth,
                    max_depth + 2
                ]
            },
            cv=3,
            scoring="r2",
            n_jobs=-1
        )

        with st.spinner(
            "Finding Best Random Forest Parameters..."
        ):
            rf_grid.fit(
                X_train,
                y_train
            )

        best_rf = rf_grid.best_estimator_

        st.subheader("Best Parameters")
        st.write(
            rf_grid.best_params_
        )

        stack_model = StackingRegressor(
            estimators=[
                ("lr", LinearRegression()),
                ("dt", DecisionTreeRegressor()),
                ("rf", best_rf)
            ],
            final_estimator=Ridge()
        )

        stack_model.fit(
            X_train,
            y_train
        )

        y_pred = stack_model.predict(
            X_test
        )

        mae = mean_absolute_error(
            y_test,
            y_pred
        )

        mse = mean_squared_error(
            y_test,
            y_pred
        )

        r2 = r2_score(
            y_test,
            y_pred
        )

        st.subheader("Model Evaluation")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "MAE",
            f"{mae:.2f}"
        )

        col2.metric(
            "MSE",
            f"{mse:.2f}"
        )

        col3.metric(
            "R² Score",
            f"{r2:.2f}"
        )

        st.subheader(
            "Actual vs Predicted"
        )

        fig1, ax1 = plt.subplots(
            figsize=(6,4)
        )

        ax1.scatter(
            y_test,
            y_pred
        )

        ax1.set_xlabel(
            "Actual"
        )

        ax1.set_ylabel(
            "Predicted"
        )

        st.pyplot(fig1)

        st.subheader(
            "Manual Prediction"
        )

        input_data = {}

        for col in feature_columns:

            input_data[col] = st.number_input(
                f"Enter {col}",
                value=float(
                    df[col].mean()
                )
            )

        if st.button(
            "Predict"
        ):

            input_df = pd.DataFrame(
                [input_data]
            )

            input_scaled = scaler.transform(
                input_df
            )

            prediction = stack_model.predict(
                input_scaled
            )[0]

            st.success(
                f"Predicted Value: {prediction:.2f}"
            )

else:

    st.info(
        "Please upload a CSV file to continue"
    )
