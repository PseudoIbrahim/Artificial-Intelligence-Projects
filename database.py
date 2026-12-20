import sqlite3
from pathlib import Path
import pandas as pd

DB_PATH = Path(__file__).parent / "diabetes_history.db"

def get_connection():
    return sqlite3.connect(DB_PATH)

def initialize_database():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patients (
                patient_id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                date_of_birth TEXT,
                gender TEXT,
                phone TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS checkups (
                checkup_id INTEGER PRIMARY KEY AUTOINCREMENT,
                patient_id INTEGER NOT NULL,
                checkup_date TEXT NOT NULL,
                age REAL NOT NULL,
                gender TEXT NOT NULL,
                hypertension INTEGER NOT NULL,
                heart_disease INTEGER NOT NULL,
                smoking_history TEXT NOT NULL,
                bmi REAL NOT NULL,
                HbA1c_level REAL NOT NULL,
                blood_glucose_level REAL NOT NULL,
                notes TEXT,
                FOREIGN KEY(patient_id) REFERENCES patients(patient_id)
            )
        """)

def add_patient(full_name, date_of_birth, gender, phone):
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO patients(full_name,date_of_birth,gender,phone) VALUES(?,?,?,?)",
            (full_name, date_of_birth, gender, phone)
        )
        return cur.lastrowid

def get_patients():
    with get_connection() as conn:
        return pd.read_sql_query("SELECT * FROM patients ORDER BY full_name", conn)

def add_checkup(patient_id, values):
    with get_connection() as conn:
        conn.execute("""
            INSERT INTO checkups(
                patient_id,checkup_date,age,gender,hypertension,heart_disease,
                smoking_history,bmi,HbA1c_level,blood_glucose_level,notes
            ) VALUES(?,?,?,?,?,?,?,?,?,?,?)
        """, (patient_id, values["checkup_date"], values["age"], values["gender"],
              values["hypertension"], values["heart_disease"], values["smoking_history"],
              values["bmi"], values["HbA1c_level"], values["blood_glucose_level"], values["notes"]))

def get_checkups(patient_id):
    with get_connection() as conn:
        return pd.read_sql_query(
            "SELECT * FROM checkups WHERE patient_id=? ORDER BY checkup_date,checkup_id",
            conn, params=(int(patient_id),)
        )
