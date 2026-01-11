from flask import Flask, render_template, request
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import os

app = Flask(__name__)

# Cargar modelo y datos
model = joblib.load('model/salary_model.pkl')
df = pd.read_csv('salarydataset.csv')
df['Education Level'] = df['Education Level'].replace({
    "Bachelor's Degree": "Bachelor's",
    "Master's Degree": "Master's",
    'phD': 'PhD'
})

job_titles = sorted(df['Job Title'].dropna().unique().tolist())
genders = sorted(df['Gender'].dropna().unique().tolist())
educations = sorted(df['Education Level'].dropna().unique().tolist())

PLOT_PATH = 'static/plots/prediction_plot.png'

@app.route('/')
def home():
    if os.path.exists(PLOT_PATH):
        os.remove(PLOT_PATH)
    return render_template('index.html', job_titles=job_titles, genders=genders, educations=educations)

@app.route('/predict', methods=['POST'])
def predict():
    # Limpiar datos del formulario
    age_str = request.form.get('age', '').strip()
    years_str = request.form.get('years_exp', '').strip()
    gender = request.form.get('gender', '').strip()
    education = request.form.get('education', '').strip()
    job_title = request.form.get('job_title', '').strip()

    # Validaciones claras
    if not age_str or not age_str.replace('.','').isdigit():
        return render_template('index.html', error="❌ Edad: Ingresa un número válido (ej: 35)", 
                               job_titles=job_titles, genders=genders, educations=educations)

    if not years_str or not years_str.replace('.','').isdigit():
        return render_template('index.html', error="❌ Años de experiencia: Ingresa un número válido (ej: 25)", 
                               job_titles=job_titles, genders=genders, educations=educations)

    try:
        age = float(age_str)
        years_exp = float(years_str)

        if age < 18 or age > 80:
            return render_template('index.html', error="❌ Edad entre 18 y 80 años", 
                                   job_titles=job_titles, genders=genders, educations=educations)
        if years_exp < 0 or years_exp > 50:
            return render_template('index.html', error="❌ Experiencia entre 0 y 50 años", 
                                   job_titles=job_titles, genders=genders, educations=educations)

        # Predicción
        input_data = pd.DataFrame({
            'Age': [age],
            'Gender': [gender],
            'Education Level': [education],
            'Job Title': [job_title],
            'Years of Experience': [years_exp]
        })

        prediction = model.predict(input_data)[0]

        # GRÁFICA SIN LÍNEA DE TENDENCIA (para evitar el error SVD)
        plt.figure(figsize=(12, 7))
        plt.scatter(df['Years of Experience'], df['Salary'], alpha=0.6, color='skyblue', s=40, label='Datos del dataset')

        # TU PUNTO DESTACADO CON ESTRELLA VERDE GRANDE
        plt.scatter(years_exp, prediction, color='green', s=600, marker='*', 
                    edgecolor='black', linewidth=3, label=f'TU SALARIO PREDICHO: ${prediction:,.0f}', zorder=10)

        plt.title('📊 Relación entre Años de Experiencia y Salario Anual', fontsize=18, fontweight='bold')
        plt.xlabel('Años de Experiencia', fontsize=14)
        plt.ylabel('Salario Anual (USD)', fontsize=14)
        plt.legend(fontsize=12, loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(PLOT_PATH, dpi=150)
        plt.close()

        return render_template('result.html',
                               prediction=round(prediction, 2),
                               age=age, gender=gender, education=education,
                               job_title=job_title, years_exp=years_exp,
                               plot_exists=True)

    except Exception as e:
        return render_template('index.html', error="Error al procesar. Usa números simples.", 
                               job_titles=job_titles, genders=genders, educations=educations)

if __name__ == '__main__':
    app.run(debug=True)
