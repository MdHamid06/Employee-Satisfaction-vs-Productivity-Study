import json
import os
import pickle

import pandas as pd
from flask import Flask, flash, redirect, render_template, url_for
from flask_wtf import FlaskForm
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from wtforms import FloatField, IntegerField, SelectField, SubmitField
from wtforms.validators import DataRequired, InputRequired, NumberRange


MODEL_PATH = './artifacts/model.bin'
VECTORIZER_PATH = './artifacts/vectorizer.bin'
PRODUCTIVITY_MODEL_PATH = './artifacts/productivity_model.bin'
PRODUCTIVITY_VECTORIZER_PATH = './artifacts/productivity_vectorizer.bin'
DATA_PATH = './Data/Employee_data.csv'


def load_pickle(path, loaded_message):
    with open(path, 'rb') as file:
        artifact = pickle.load(file)
    print(loaded_message)
    return artifact


model = load_pickle(MODEL_PATH, "Model has been loaded !")
dv = load_pickle(VECTORIZER_PATH, "DV has been loaded !")


def prepare_employee_dataframe():
    df = pd.read_csv(DATA_PATH)
    df = df.drop_duplicates()

    for col in df.select_dtypes(include=['float64', 'int64']).columns:
        df[col] = df[col].fillna(df[col].median())

    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna(df[col].mode()[0])
        df[col] = df[col].str.strip()

    return df


def train_productivity_artifacts():
    df = prepare_employee_dataframe()
    drop_columns = [
        'Employee_ID',
        'Hire_Date',
        'Resigned',
        'Employee_Satisfaction_Score',
        'Productivity'
    ]

    X = df.drop(columns=drop_columns)
    y = df['Productivity']

    productivity_vectorizer = DictVectorizer(sparse=True)
    X_transformed = productivity_vectorizer.fit_transform(X.to_dict(orient='records'))

    productivity_model = LinearRegression()
    productivity_model.fit(X_transformed, y)

    with open(PRODUCTIVITY_MODEL_PATH, 'wb') as file:
        pickle.dump(productivity_model, file)

    with open(PRODUCTIVITY_VECTORIZER_PATH, 'wb') as file:
        pickle.dump(productivity_vectorizer, file)

    return productivity_model, productivity_vectorizer


def load_productivity_artifacts():
    if os.path.exists(PRODUCTIVITY_MODEL_PATH) and os.path.exists(PRODUCTIVITY_VECTORIZER_PATH):
        productivity_model = load_pickle(PRODUCTIVITY_MODEL_PATH, "Productivity model has been loaded !")
        productivity_vectorizer = load_pickle(PRODUCTIVITY_VECTORIZER_PATH, "Productivity DV has been loaded !")
        return productivity_model, productivity_vectorizer

    print("Productivity model not found. Training a lightweight model now...")
    return train_productivity_artifacts()


productivity_model, productivity_dv = load_productivity_artifacts()


def build_employee_payload(form):
    return {
        'Department': form.department.data,
        'Gender': form.gender.data,
        'Age': form.age.data,
        'Job_Title': form.job_title.data,
        'Years_At_Company': form.years_at_company.data,
        'Education_Level': form.education_level.data,
        'Performance_Score': form.performance_score.data,
        'Monthly_Salary': form.monthly_salary.data,
        'Work_Hours_Per_Week': form.work_hours_per_week.data,
        'Projects_Handled': form.projects_handled.data,
        'Overtime_Hours': form.overtime_hours.data,
        'Sick_Days': form.sick_days.data,
        'Remote_Work_Frequency': form.remote_work_frequency.data,
        'Team_Size': form.team_size.data,
        'Training_Hours': form.training_hours.data,
        'Promotions': form.promotions.data
    }


def make_chart_payload():
    df = prepare_employee_dataframe()

    department_counts = df['Department'].value_counts().sort_values(ascending=False)
    gender_counts = df['Gender'].value_counts().sort_values(ascending=False)
    education_counts = df['Education_Level'].value_counts().sort_values(ascending=False)
    job_counts = df['Job_Title'].value_counts().sort_values(ascending=False)
    resigned_counts = df['Resigned'].map({True: 'Resigned', False: 'Active'}).value_counts()

    age_bins = pd.cut(
        df['Age'],
        bins=[17, 25, 35, 45, 55, 70],
        labels=['18-25', '26-35', '36-45', '46-55', '56-70']
    ).value_counts().sort_index()

    department_metrics = df.groupby('Department')[[
        'Employee_Satisfaction_Score',
        'Productivity'
    ]].mean().round(2).sort_values('Employee_Satisfaction_Score', ascending=False)

    remote_metrics = df.groupby('Remote_Work_Frequency')[[
        'Employee_Satisfaction_Score',
        'Productivity'
    ]].mean().round(2).sort_index()

    return {
        'departmentCounts': {
            'labels': department_counts.index.tolist(),
            'values': department_counts.astype(int).tolist()
        },
        'genderCounts': {
            'labels': gender_counts.index.tolist(),
            'values': gender_counts.astype(int).tolist()
        },
        'educationCounts': {
            'labels': education_counts.index.tolist(),
            'values': education_counts.astype(int).tolist()
        },
        'jobCounts': {
            'labels': job_counts.index.tolist(),
            'values': job_counts.astype(int).tolist()
        },
        'ageBands': {
            'labels': age_bins.index.astype(str).tolist(),
            'values': age_bins.astype(int).tolist()
        },
        'resignedCounts': {
            'labels': resigned_counts.index.tolist(),
            'values': resigned_counts.astype(int).tolist()
        },
        'departmentMetrics': {
            'labels': department_metrics.index.tolist(),
            'satisfaction': department_metrics['Employee_Satisfaction_Score'].tolist(),
            'productivity': department_metrics['Productivity'].tolist()
        },
        'remoteMetrics': {
            'labels': remote_metrics.index.astype(str).tolist(),
            'satisfaction': remote_metrics['Employee_Satisfaction_Score'].tolist(),
            'productivity': remote_metrics['Productivity'].tolist()
        },
        'summary': {
            'employees': int(len(df)),
            'departments': int(df['Department'].nunique()),
            'avgSatisfaction': round(float(df['Employee_Satisfaction_Score'].mean()), 2),
            'avgProductivity': round(float(df['Productivity'].mean()), 2)
        }
    }


app = Flask(__name__)
app.config['SECRET_KEY'] = '$$$FLSK'


class EmployeeForm(FlaskForm):
    department = SelectField('Department', choices=[
        ('IT', 'IT'), ('HR', 'HR'), ('Finance', 'Finance'),
        ('Operations', 'Operations'), ('Sales', 'Sales'), ('Customer Support', 'Customer Support'),
        ('Engineering', 'Engineering'), ('Marketing', 'Marketing'), ('Legal', 'Legal')
    ], validators=[DataRequired()])

    gender = SelectField('Gender', choices=[
        ('Male', 'Male'), ('Female', 'Female'), ('Other', 'Other')
    ], validators=[DataRequired()])

    age = IntegerField('Age', validators=[DataRequired(), NumberRange(min=18, max=70)])
    job_title = SelectField('Job Title', choices=[
        ('Specialist', 'Specialist'), ('Developer', 'Developer'), ('Analyst', 'Analyst'),
        ('Manager', 'Manager'), ('Technician', 'Technician'), ('Engineer', 'Engineer'),
        ('Consultant', 'Consultant')
    ], validators=[DataRequired()])
    years_at_company = IntegerField('Years at Company', validators=[DataRequired()])
    education_level = SelectField('Education Level', choices=[
        ('High School', 'High School'),
        ("Bachelor", "Bachelor's Degree"),
        ("Master", "Master's Degree"),
        ("PhD", "Doctorate")
    ], validators=[DataRequired()])

    performance_score = IntegerField('Performance Score', validators=[DataRequired(), NumberRange(min=1, max=10)])
    monthly_salary = FloatField('Monthly Salary', validators=[DataRequired()])
    work_hours_per_week = IntegerField('Work Hours per Week', validators=[DataRequired(), NumberRange(min=0, max=148)])
    projects_handled = IntegerField('Projects Handled', validators=[DataRequired()])
    overtime_hours = IntegerField('Overtime Hours', validators=[DataRequired()])
    sick_days = IntegerField('Sick Days', validators=[DataRequired()])
    remote_work_frequency = IntegerField('Remote Work Frequency', validators=[DataRequired()])
    team_size = IntegerField('Team Size', validators=[DataRequired()])
    training_hours = IntegerField('Training Hours', validators=[DataRequired()])
    promotions = IntegerField('Promotions', validators=[InputRequired("You got to enter some rating!")])
    submit = SubmitField('Predict Scores')


@app.route('/', methods=['GET', 'POST'])
def home():
    form = EmployeeForm()
    if form.validate_on_submit():
        flash("Prediction successfully submitted!", "success")
        data = build_employee_payload(form)

        productivity_data = productivity_dv.transform(data)
        productivity_score = float(productivity_model.predict(productivity_data)[0])

        satisfaction_payload = data.copy()
        satisfaction_payload['Productivity'] = productivity_score
        satisfaction_data = dv.transform(satisfaction_payload)
        satisfaction_score = float(model.predict(satisfaction_data)[0])

        return redirect(url_for(
            'result',
            satisfaction_score=round(satisfaction_score, 2),
            productivity_score=round(productivity_score, 2)
        ), code=303)

    return render_template('index.html', form=form)


@app.route('/result/<satisfaction_score>/<productivity_score>', methods=['GET'])
def result(satisfaction_score, productivity_score):
    return render_template(
        'result.html',
        satisfaction_score=float(satisfaction_score),
        productivity_score=float(productivity_score),
        satisfaction_message="Satisfaction prediction ready"
    )


@app.route('/demographics')
def demographics():
    chart_payload = make_chart_payload()
    return render_template(
        'demographics.html',
        chart_payload=json.dumps(chart_payload),
        summary=chart_payload['summary']
    )


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000, debug=True)
