from flask import Flask, render_template, request, redirect, session, flash, jsonify, url_for
from werkzeug.security import generate_password_hash, check_password_hash
from db_config import users
import face_monitor
import os
import pickle

app = Flask(__name__)
app.secret_key = "emotibuddy_secret_key"

# ============ LOGIN ============ #
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        user = users.find_one({"email": email})

        if user and check_password_hash(user["password"], password):
            session["user"] = {
                "email": user["email"],
                "name": user.get("name", email.split("@")[0])
            }

            flash("Welcome back!", "success")
            label_name = session["user"]["name"]

            # Create labels.pkl if it doesn’t exist (first-time user)
            if not os.path.exists("labels.pkl"):
                flash("No face data found — capturing your face now.", "info")
                face_monitor.capture_user(label_name)
                flash("Your face has been trained successfully!", "success")
            else:
                try:
                    # Check if user's label is already trained
                    with open("labels.pkl", "rb") as f:
                        trained_labels = pickle.load(f)
                    if label_name not in trained_labels:
                        face_monitor.capture_user(label_name)
                        flash("Your face has been trained successfully!", "success")
                except Exception as e:
                    print("⚠️ Error reading labels.pkl:", e)

            return redirect(url_for("dashboard"))
        else:
            flash("Invalid credentials. Please try again.", "danger")

    return render_template("login.html")


# ============ REGISTER ============ #
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        name = request.form["name"]
        password = generate_password_hash(request.form["password"])

        if users.find_one({"email": email}):
            flash("User already exists!", "danger")
        else:
            users.insert_one({"email": email, "name": name, "password": password})
            flash("Registration successful! Please login.", "success")
            return redirect(url_for("login"))

    return render_template("register.html")


# ============ DASHBOARD ============ #
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", user=session["user"])


# ============ START MONITORING ============ #
@app.route("/start_monitor")
def start_monitor_route():
    if "user" not in session:
        return redirect(url_for("login"))

    label_name = session["user"]["name"]
    face_monitor.start_monitor(label_name)
    flash("Real-time monitoring started.", "info")
    return redirect(url_for("dashboard"))


# ============ STOP MONITORING ============ #
@app.route("/stop_monitor")
def stop_monitor_route():
    face_monitor.stop_monitor()
    flash("Monitoring stopped.", "info")
    return redirect(url_for("dashboard"))


# ============ LIVE ALERT POLLING ============ #
@app.route("/live_alert")
def live_alert():
    msg = face_monitor.get_live_alert()
    return jsonify({"alert": msg})


# ============ LOGOUT ============ #
@app.route("/logout")
def logout():
    session.pop("user", None)
    flash("Logged out successfully.", "info")
    return redirect(url_for("login"))


# ============ MAIN ============ #
if __name__ == "__main__":
    # Make sure uploads folder exists (for face captures)
    os.makedirs("dataset", exist_ok=True)
    app.run(debug=True, host="0.0.0.0", port=5000)
