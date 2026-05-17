import streamlit as st
import pandas as pd
import os
import cv2
import time
from deepface import DeepFace
from datetime import datetime
import subprocess

# Page config
st.set_page_config(
    page_title="Face Attendance System",
    page_icon="👤",
    layout="wide"
)

# Custom CSS
st.markdown("""
    <style>
    .main { background-color: #f5f7fa; }
    .stButton>button {
        width: 100%;
        border-radius: 8px;
        height: 45px;
        font-weight: bold;
    }
    .metric-card {
        background: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

st.title("👤 Face Recognition Attendance System")
st.markdown("---")

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Register Face", "Run Attendance", "View Records"])

known_faces_dir = "known-faces"
os.makedirs(known_faces_dir, exist_ok=True)

# ─── DASHBOARD ───────────────────────────────────────────────
if page == "Dashboard":
    st.header("📊 Dashboard")

    col1, col2, col3 = st.columns(3)

    # Count registered faces
    registered = len([f for f in os.listdir(known_faces_dir)
                      if f.endswith(".jpg") or f.endswith(".png")])

    # Count today's attendance
    today = datetime.now().strftime("%Y-%m-%d")
    today_count = 0
    total_count = 0

    if os.path.exists("attendance.csv"):
        df = pd.read_csv("attendance.csv")
        total_count = len(df)
        today_count = len(df[df["Date"] == today])

    with col1:
        st.metric("👥 Registered People", registered)
    with col2:
        st.metric("✅ Today's Attendance", today_count)
    with col3:
        st.metric("📋 Total Records", total_count)

    st.markdown("---")

    # Recent attendance
    if os.path.exists("attendance.csv"):
        st.subheader("🕐 Recent Attendance")
        df = pd.read_csv("attendance.csv")
        st.dataframe(df.tail(10).iloc[::-1], use_container_width=True)

        # Chart
        st.subheader("📈 Attendance by Person")
        chart_data = df.groupby("Name").size().reset_index(name="Count")
        st.bar_chart(chart_data.set_index("Name"))
    else:
        st.info("No attendance records yet. Run the attendance system first!")

# ─── REGISTER FACE ───────────────────────────────────────────
elif page == "Register Face":
    st.header("📸 Register New Face")

    # Show registered faces
    st.subheader("Already Registered")
    faces = [f for f in os.listdir(known_faces_dir)
             if f.endswith(".jpg") or f.endswith(".png")]

    if faces:
        cols = st.columns(4)
        for i, face in enumerate(faces):
            with cols[i % 4]:
                img_path = os.path.join(known_faces_dir, face)
                st.image(img_path, caption=os.path.splitext(face)[0], width=150)
    else:
        st.info("No faces registered yet.")

    st.markdown("---")
    st.subheader("Register New Person")

    name = st.text_input("Enter Person's Name")

    # Option 1 - Upload photo
    uploaded = st.file_uploader("Upload a clear face photo", type=["jpg", "jpeg", "png"])

    if uploaded and name:
        if st.button("✅ Register from Upload"):
            path = f"{known_faces_dir}/{name}.jpg"
            with open(path, "wb") as f:
                f.write(uploaded.getbuffer())
            st.success(f"✅ {name} registered successfully!")
            st.image(path, width=200)

    st.markdown("---")

    # Option 2 - Capture from webcam
    st.subheader("Or Capture from Webcam")
    if name:
        if st.button("📷 Capture from Webcam"):
            with st.spinner("Capturing in 3 seconds... look at the camera!"):
                time.sleep(3)
                cam = cv2.VideoCapture(0)
                ret, frame = cam.read()
                if ret:
                    path = f"{known_faces_dir}/{name}.jpg"
                    cv2.imwrite(path, frame)
                    st.success(f"✅ Face captured for {name}!")
                    st.image(path, width=200)
                else:
                    st.error("Could not access webcam!")
                cam.release()
    else:
        st.warning("Please enter a name first!")

    # Delete face
    st.markdown("---")
    st.subheader("🗑️ Remove a Person")
    if faces:
        to_delete = st.selectbox("Select person to remove",
                                  [os.path.splitext(f)[0] for f in faces])
        if st.button("🗑️ Delete", type="primary"):
            os.remove(f"{known_faces_dir}/{to_delete}.jpg")
            st.success(f"✅ {to_delete} removed!")
            st.rerun()

# ─── RUN ATTENDANCE ──────────────────────────────────────────
elif page == "Run Attendance":
    st.header("🎯 Run Attendance System")

    faces = [f for f in os.listdir(known_faces_dir)
             if f.endswith(".jpg") or f.endswith(".png")]

    if not faces:
        st.warning("No faces registered! Please register faces first.")
    else:
        st.info(f"✅ {len(faces)} people registered. Ready to mark attendance.")

        duration = st.slider("Run for how many seconds?", 10, 120, 30)

        if st.button("▶️ Start Attendance", type="primary"):
            marked = []
            progress = st.progress(0)
            status = st.empty()
            result_box = st.empty()

            cam = cv2.VideoCapture(0)
            start_time = time.time()
            marked_today = set()

            while time.time() - start_time < duration:
                elapsed = time.time() - start_time
                progress.progress(int(elapsed / duration * 100))
                status.info(f"⏱️ Running... {int(duration - elapsed)} seconds left")

                ret, frame = cam.read()
                if not ret:
                    break

                cv2.imwrite("temp_frame.jpg", frame)

                try:
                    for file in faces:
                        known_path = os.path.join(known_faces_dir, file)
                        result = DeepFace.verify("temp_frame.jpg", known_path,
                                                  enforce_detection=False)
                        if result["verified"]:
                            name = os.path.splitext(file)[0]
                            if name not in marked_today:
                                marked_today.add(name)
                                now = datetime.now()
                                date = now.strftime("%Y-%m-%d")
                                time_str = now.strftime("%H:%M:%S")

                                df = pd.DataFrame([[name, date, time_str]],
                                                   columns=["Name", "Date", "Time"])
                                file_exists = os.path.exists("attendance.csv")
                                df.to_csv("attendance.csv", mode="a",
                                          header=not file_exists, index=False)
                                marked.append(name)
                                result_box.success(f"✅ Marked: {', '.join(marked)}")
                except:
                    pass

                time.sleep(2)

            cam.release()
            if os.path.exists("temp_frame.jpg"):
                os.remove("temp_frame.jpg")

            progress.progress(100)
            status.success("✅ Attendance session completed!")
            if marked:
                st.success(f"Marked attendance for: {', '.join(marked)}")
            else:
                st.warning("No faces recognized. Try again!")

# ─── VIEW RECORDS ─────────────────────────────────────────────
elif page == "View Records":
    st.header("📋 Attendance Records")

    if not os.path.exists("attendance.csv"):
        st.info("No attendance records yet!")
    else:
        df = pd.read_csv("attendance.csv")

        # Filters
        col1, col2 = st.columns(2)
        with col1:
            names = ["All"] + list(df["Name"].unique())
            selected_name = st.selectbox("Filter by Name", names)
        with col2:
            dates = ["All"] + list(df["Date"].unique())
            selected_date = st.selectbox("Filter by Date", dates)

        # Apply filters
        filtered = df.copy()
        if selected_name != "All":
            filtered = filtered[filtered["Name"] == selected_name]
        if selected_date != "All":
            filtered = filtered[filtered["Date"] == selected_date]

        st.dataframe(filtered, use_container_width=True)
        st.markdown(f"**Total Records: {len(filtered)}**")

        # Download button
        csv = filtered.to_csv(index=False)
        st.download_button(
            label="⬇️ Download as CSV",
            data=csv,
            file_name="attendance_report.csv",
            mime="text/csv"
        )
