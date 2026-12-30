"""
RAINGUARD - AI Flood Early Warning Prototype
=============================================

Demo pipeline:
ECMWF + GFS + ICON + sensor/environmental data
        -> Random Forest + XGBoost
        -> flood probability
        -> alert engine
        -> SMS / push / authority / siren hooks

IMPORTANT:
- The weather values in this file are SIMULATED demonstration inputs.
- Replace them with live API/sensor values for a real deployment.
- The synthetic training labels are also for demonstration only.
- For a real model, train on historical observed flood/rainfall data.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# Optional SMS support
try:
    from twilio.rest import Client
except ImportError:
    Client = None


# ============================================================
# CONFIGURATION
# ============================================================

LOCATION = "Coimbatore"

# Add your Twilio credentials to enable real SMS.
# Keep as None to run in demo/console mode.
TWILIO_ACCOUNT_SID = None
TWILIO_AUTH_TOKEN = None
TWILIO_PHONE_NUMBER = None
USER_PHONE_NUMBER = None


# ============================================================
# 1. CREATE DEMONSTRATION TRAINING DATA
# ============================================================

def create_demo_training_data(n=5000, seed=42):
    np.random.seed(seed)

    data = pd.DataFrame({
        "ecmwf_rainfall": np.random.uniform(0, 150, n),
        "gfs_rainfall": np.random.uniform(0, 150, n),
        "icon_rainfall": np.random.uniform(0, 150, n),

        "rainfall_1h": np.random.uniform(0, 50, n),
        "rainfall_6h": np.random.uniform(0, 100, n),
        "rainfall_24h": np.random.uniform(0, 200, n),

        "soil_moisture": np.random.uniform(10, 100, n),
        "river_level": np.random.uniform(0, 10, n),
        "river_level_change": np.random.uniform(-1, 2, n),

        "temperature": np.random.uniform(20, 40, n),
        "humidity": np.random.uniform(30, 100, n),
        "wind_speed": np.random.uniform(0, 50, n),

        "elevation": np.random.uniform(50, 1000, n),
        "slope": np.random.uniform(0, 30, n),
        "historical_flood_score": np.random.uniform(0, 1, n)
    })

    # Synthetic target ONLY for demonstration.
    risk_score = (
        0.20 * data["ecmwf_rainfall"] / 150 +
        0.15 * data["gfs_rainfall"] / 150 +
        0.15 * data["icon_rainfall"] / 150 +
        0.10 * data["rainfall_6h"] / 100 +
        0.10 * data["rainfall_24h"] / 200 +
        0.08 * data["soil_moisture"] / 100 +
        0.08 * data["river_level"] / 10 +
        0.05 * data["river_level_change"].clip(0, 2) / 2 +
        0.05 * data["humidity"] / 100 +
        0.04 * data["historical_flood_score"]
    )

    data["flood"] = (risk_score > 0.45).astype(int)

    return data


FEATURES = [
    "ecmwf_rainfall",
    "gfs_rainfall",
    "icon_rainfall",
    "rainfall_1h",
    "rainfall_6h",
    "rainfall_24h",
    "soil_moisture",
    "river_level",
    "river_level_change",
    "temperature",
    "humidity",
    "wind_speed",
    "elevation",
    "slope",
    "historical_flood_score"
]


# ============================================================
# 2. TRAIN RANDOM FOREST + XGBOOST
# ============================================================

def train_models():
    data = create_demo_training_data()

    X = data[FEATURES]
    y = data["flood"]

    random_forest = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight="balanced"
    )
    random_forest.fit(X, y)

    xgboost_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42
    )
    xgboost_model.fit(X, y)

    return random_forest, xgboost_model


# ============================================================
# 3. NWP MODEL STATISTICS
# ============================================================

def calculate_nwp_statistics(ecmwf, gfs, icon):
    forecasts = [ecmwf, gfs, icon]
    mean_rainfall = float(np.mean(forecasts))
    spread = float(np.max(forecasts) - np.min(forecasts))
    return mean_rainfall, spread


# ============================================================
# 4. FLOOD PREDICTION
# ============================================================

def predict_flood(random_forest, xgboost_model, weather):
    input_data = pd.DataFrame([weather])

    rf_probability = float(
        random_forest.predict_proba(input_data[FEATURES])[0][1]
    )

    xgb_probability = float(
        xgboost_model.predict_proba(input_data[FEATURES])[0][1]
    )

    # Demonstration ensemble weights.
    # Optimize these using validation data in a real project.
    final_probability = (
        0.40 * rf_probability +
        0.60 * xgb_probability
    )

    return rf_probability, xgb_probability, final_probability


# ============================================================
# 5. ALERT ENGINE
# ============================================================

def determine_alert(rainfall, flood_probability, river_level_change):
    """
    Alert rules for the prototype.

    NORMAL:
        No notification.

    WARNING:
        Push notification.

    HIGH:
        SMS + push notification.

    CRITICAL:
        SMS + push + authority + IoT siren.
    """

    if flood_probability >= 0.80 and river_level_change > 0.5:
        return "CRITICAL"

    if flood_probability >= 0.60 or rainfall >= 50:
        return "HIGH"

    if rainfall >= 30:
        return "WARNING"

    return "NORMAL"


# ============================================================
# 6. ALERT MESSAGE
# ============================================================

def create_message(location, alert_level, rainfall, probability):
    probability_percent = probability * 100

    if alert_level == "CRITICAL":
        return (
            "RAINGUARD EMERGENCY ALERT\n"
            f"Location: {location}\n"
            f"Flood risk: {probability_percent:.1f}%\n"
            f"Expected rainfall: {rainfall:.1f} mm\n"
            "Risk level: CRITICAL\n"
            "Take immediate precautions and follow local "
            "authority instructions."
        )

    if alert_level == "HIGH":
        return (
            "RAINGUARD HIGH RISK ALERT\n"
            f"Location: {location}\n"
            f"Flood risk: {probability_percent:.1f}%\n"
            f"Expected rainfall: {rainfall:.1f} mm\n"
            "Risk level: HIGH\n"
            "Avoid flood-prone and low-lying areas."
        )

    if alert_level == "WARNING":
        return (
            "RAINGUARD WEATHER WARNING\n"
            f"Location: {location}\n"
            f"Expected rainfall: {rainfall:.1f} mm\n"
            "Risk level: WARNING\n"
            "Stay alert for changing weather conditions."
        )

    return (
        "RAINGUARD\n"
        f"Location: {location}\n"
        "Risk level: NORMAL\n"
        "No immediate flood warning."
    )


# ============================================================
# 7. SMS
# ============================================================

def send_sms(message):
    credentials_available = all([
        TWILIO_ACCOUNT_SID,
        TWILIO_AUTH_TOKEN,
        TWILIO_PHONE_NUMBER,
        USER_PHONE_NUMBER
    ])

    if not credentials_available:
        print("\n[DEMO] SMS NOT CONFIGURED")
        print(message)
        return False

    if Client is None:
        print("\nTwilio is not installed.")
        print("Install it with: pip install twilio")
        return False

    try:
        client = Client(
            TWILIO_ACCOUNT_SID,
            TWILIO_AUTH_TOKEN
        )

        sms = client.messages.create(
            body=message,
            from_=TWILIO_PHONE_NUMBER,
            to=USER_PHONE_NUMBER
        )

        print("\nSMS SENT")
        print("Message ID:", sms.sid)
        return True

    except Exception as error:
        print("\nSMS ERROR:")
        print(error)
        return False


# ============================================================
# 8. PUSH NOTIFICATION HOOK
# ============================================================

def send_push_notification(message):
    """
    Replace this function with Firebase Cloud Messaging,
    OneSignal, or another notification provider.
    """
    print("\n[PUSH NOTIFICATION]")
    print(message)


# ============================================================
# 9. AUTHORITY ALERT HOOK
# ============================================================

def notify_authority(message):
    """
    Replace this with your authority dashboard/API,
    email/SMS gateway, or emergency-management integration.
    """
    print("\n[AUTHORITY NOTIFICATION]")
    print(message)


# ============================================================
# 10. IoT SIREN HOOK
# ============================================================

def activate_iot_siren():
    """
    Replace this with MQTT/HTTP communication to an ESP32,
    Arduino gateway, or other connected siren controller.
    """
    print("\n[IoT SIREN]")
    print("Emergency siren activation command issued.")


# ============================================================
# 11. NOTIFICATION ENGINE
# ============================================================

def notification_engine(alert_level, message):
    print("\n================================")
    print("RAINGUARD NOTIFICATION ENGINE")
    print("================================")

    if alert_level == "NORMAL":
        print("GREEN / NORMAL")
        print("No notification sent.")

    elif alert_level == "WARNING":
        print("YELLOW / WARNING")
        send_push_notification(message)

    elif alert_level == "HIGH":
        print("ORANGE / HIGH RISK")
        send_sms(message)
        send_push_notification(message)

    elif alert_level == "CRITICAL":
        print("RED / CRITICAL")
        send_sms(message)
        send_push_notification(message)
        notify_authority(message)
        activate_iot_siren()


# ============================================================
# 12. SIMULATED LIVE INPUT
# ============================================================

def get_demo_live_weather():
    """
    These values simulate what would normally come from
    ECMWF/GFS/ICON forecast APIs and local sensors.
    """

    return {
        "ecmwf_rainfall": 70,
        "gfs_rainfall": 62,
        "icon_rainfall": 74,

        "rainfall_1h": 18,
        "rainfall_6h": 55,
        "rainfall_24h": 110,

        "soil_moisture": 87,
        "river_level": 8.2,
        "river_level_change": 1.2,

        "temperature": 27,
        "humidity": 91,
        "wind_speed": 22,

        "elevation": 250,
        "slope": 4,

        "historical_flood_score": 0.85
    }


# ============================================================
# 13. MAIN RAINGUARD PROGRAM
# ============================================================

def main():
    print("\n==============================================")
    print("             RAINGUARD")
    print("      AI FLOOD EARLY WARNING SYSTEM")
    print("==============================================")

    print("\nTraining demonstration models...")
    random_forest, xgboost_model = train_models()
    print("Models ready.")

    # Replace this with live API/sensor data in production.
    live_weather = get_demo_live_weather()

    rf_probability, xgb_probability, final_probability = (
        predict_flood(
            random_forest,
            xgboost_model,
            live_weather
        )
    )

    nwp_mean, nwp_spread = calculate_nwp_statistics(
        live_weather["ecmwf_rainfall"],
        live_weather["gfs_rainfall"],
        live_weather["icon_rainfall"]
    )

    alert_level = determine_alert(
        rainfall=nwp_mean,
        flood_probability=final_probability,
        river_level_change=live_weather["river_level_change"]
    )

    message = create_message(
        location=LOCATION,
        alert_level=alert_level,
        rainfall=nwp_mean,
        probability=final_probability
    )

    print("\nLOCATION")
    print("--------------------------------")
    print(LOCATION)

    print("\nNWP FORECASTS")
    print("--------------------------------")
    print(f"ECMWF : {live_weather['ecmwf_rainfall']} mm")
    print(f"GFS   : {live_weather['gfs_rainfall']} mm")
    print(f"ICON  : {live_weather['icon_rainfall']} mm")
    print(f"Mean  : {nwp_mean:.1f} mm")
    print(f"Spread: {nwp_spread:.1f} mm")

    print("\nCURRENT CONDITIONS")
    print("--------------------------------")
    print(f"1-hour rainfall : {live_weather['rainfall_1h']} mm")
    print(f"6-hour rainfall : {live_weather['rainfall_6h']} mm")
    print(f"24-hour rainfall: {live_weather['rainfall_24h']} mm")
    print(f"Soil moisture   : {live_weather['soil_moisture']}%")
    print(f"River level     : {live_weather['river_level']} m")
    print(
        "River change    : "
        f"{live_weather['river_level_change']} m"
    )

    print("\nAI PREDICTION")
    print("--------------------------------")
    print(f"Random Forest : {rf_probability * 100:.1f}%")
    print(f"XGBoost       : {xgb_probability * 100:.1f}%")
    print(f"Final Risk    : {final_probability * 100:.1f}%")

    print("\nALERT DECISION")
    print("--------------------------------")
    print(f"Risk level: {alert_level}")

    print("\nALERT MESSAGE")
    print("--------------------------------")
    print(message)

    notification_engine(alert_level, message)

    print("\n==============================================")
    print("          RAINGUARD RUN COMPLETE")
    print("==============================================")


if __name__ == "__main__":
    main()
