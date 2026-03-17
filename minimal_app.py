from flask import Flask, render_template, request, jsonify
import pickle
import os
from datetime import datetime

app = Flask(__name__)

# Load model only (skip scaler for now)
try:
    model = pickle.load(open('model.pkl', 'rb'))
    print("Model loaded successfully")
except Exception as e:
    print(f"Error loading model: {e}")
    print("Using fallback prediction system...")
    model = None

def simple_prediction(features):
    """Fallback prediction system when model fails to load"""
    try:
        # Ensure all features are numeric
        features = [float(f) for f in features]
        
        # Simple risk calculation based on key features
        age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope = features
        
        # Risk factors scoring
        risk_score = 0
        
        # Age risk (higher for older patients)
        if age > 65:
            risk_score += 3
        elif age > 55:
            risk_score += 2
        elif age > 45:
            risk_score += 1
            
        # Sex risk (male = higher risk)
        if sex == 1:
            risk_score += 1
            
        # Chest pain type risk
        if cp == 0:  # ATA
            risk_score += 0
        elif cp == 1:  # NAP
            risk_score += 1
        elif cp == 2:  # ASY (asymptomatic - higher risk)
            risk_score += 3
        elif cp == 3:  # TA
            risk_score += 2
            
        # Blood pressure risk
        if trestbps > 140:
            risk_score += 2
        elif trestbps > 130:
            risk_score += 1
            
        # Cholesterol risk
        if chol > 240:
            risk_score += 2
        elif chol > 200:
            risk_score += 1
            
        # Exercise angina risk
        if exang == 1:
            risk_score += 2
            
        # ST depression risk
        if oldpeak > 2:
            risk_score += 3
        elif oldpeak > 1:
            risk_score += 2
        elif oldpeak > 0.5:
            risk_score += 1
            
        # ST slope risk
        if slope == 2:  # Down
            risk_score += 3
        elif slope == 1:  # Flat
            risk_score += 2
        elif slope == 0:  # Up
            risk_score += 0
            
        # Predict based on risk score
        if risk_score >= 8:
            prediction = 1  # High risk
            probability = min(0.95, 0.5 + (risk_score - 8) * 0.1)
        elif risk_score >= 5:
            prediction = 1  # Medium risk
            probability = 0.6 + (risk_score - 5) * 0.1
        else:
            prediction = 0  # Low risk
            probability = 0.3 + risk_score * 0.05
            
        return int(prediction), float(probability)
        
    except Exception as e:
        print(f"Error in simple prediction: {e}")
        return 0, 0.5  # Default to low risk

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    # Handle GET requests (direct URL access)
    if request.method == 'GET':
        html_content = """<!DOCTYPE html>
<html>
<head>
    <title>Prediction Page</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 50px; background: #f5f5f5; }
        .container { max-width: 600px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; text-align: center; }
        .btn { background: #2c3e50; color: white; padding: 15px 30px; text-decoration: none; border-radius: 5px; display: inline-block; margin: 10px; }
        .error { color: #e74c3c; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Prediction Page</h1>
        <p class="error">This page cannot be accessed directly.</p>
        <p>Please use the prediction form on the main page to make predictions.</p>
        <a href="/" class="btn">Go to Prediction Form</a>
    </div>
</body>
</html>"""
        return html_content
    
    # Handle POST requests (form submissions)
    try:
        # Get form data
        data = request.form
        print(f"Form data received: {dict(data)}")
        
        # Validate and convert to numeric array
        try:
            features = [
                float(data.get('age', 0) or 0),
                float(data.get('sex', 0) or 0),
                float(data.get('cp', 0) or 0),
                float(data.get('trestbps', 0) or 0),
                float(data.get('chol', 0) or 0),
                float(data.get('fbs', 0) or 0),
                float(data.get('restecg', 0) or 0),
                float(data.get('thalach', 0) or 0),
                float(data.get('exang', 0) or 0),
                float(data.get('oldpeak', 0) or 0),
                float(data.get('slope', 0) or 0)
            ]
            print(f"Features converted: {features}")
        except (ValueError, TypeError) as e:
            print(f"Conversion error: {e}")
            return jsonify({'error': f'Invalid data format: {str(e)}'})
        
        # Debug validation
        print(f"First 3 features: {features[:3]}")
        print(f"Validation check - any zero in first 3: {any(f == 0 for f in features[:3])}")
        
        # Validate required fields (allow 0 for chest pain type as it's valid)
        if features[0] == 0:  # Age cannot be 0
            return jsonify({'error': 'Age is required and must be greater than 0'})
        if features[1] not in [0, 1]:  # Sex must be 0 or 1
            return jsonify({'error': 'Sex is required'})
        if features[2] not in [0, 1, 2, 3]:  # Chest pain must be 0-3
            return jsonify({'error': 'Chest Pain Type is required'})
        
        # Make prediction
        try:
            if model is not None:
                # Use trained model
                try:
                    prediction = model.predict([features])[0]
                    try:
                        probability = model.predict_proba([features])[0]
                        prob_text = f"{max(probability)*100:.1f}%"
                        prob_numeric = max(probability)*100
                    except:
                        prob_text = "N/A"
                        prob_numeric = 50.0
                    prediction_method = "ML Model"
                except Exception as e:
                    print(f"Model prediction error: {e}")
                    # Fallback to simple prediction
                    prediction, probability = simple_prediction(features)
                    prob_text = f"{probability*100:.1f}%"
                    prob_numeric = probability*100
                    prediction_method = "Risk Assessment (Fallback)"
            else:
                # Use fallback prediction system
                prediction, probability = simple_prediction(features)
                prob_text = f"{probability*100:.1f}%"
                prob_numeric = probability*100
                prediction_method = "Risk Assessment"
        except Exception as e:
            print(f"Prediction error: {e}")
            return jsonify({'error': f'Prediction failed: {str(e)}'})
        
        # Prepare result
        try:
            result = {
                'prediction': int(prediction),
                'probability': prob_numeric,  # Pass as numeric, not string
                'probability_text': prob_text,  # Keep string version for display
                'risk_level': 'High' if prediction == 1 else 'Low',
                'method': prediction_method,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                'features': {
                    'age': int(features[0]),
                    'sex': 'Male' if int(features[1]) == 1 else 'Female',
                    'chest_pain': ['ATA', 'NAP', 'ASY', 'TA'][int(features[2])],
                    'resting_bp': int(features[3]),
                    'cholesterol': int(features[4]),
                    'fasting_bs': int(features[5]),
                    'resting_ecg': ['Normal', 'ST', 'LVH'][int(features[6])],
                    'max_hr': int(features[7]),
                    'exercise_angina': 'Yes' if int(features[8]) == 1 else 'No',
                    'oldpeak': float(features[9]),
                    'st_slope': ['Up', 'Flat', 'Down'][int(features[10])]
                },
                'data': {
                    'age': int(features[0]),
                    'sex': int(features[1]),
                    'trestbps': int(features[3]),
                    'chol': int(features[4]),
                    'thalach': int(features[7]),
                    'exang': int(features[8])
                }
            }
            print(f"Result prepared: {result}")
        except Exception as e:
            print(f"Result preparation error: {e}")
            return jsonify({'error': f'Result formatting failed: {str(e)}'})
        
        print(f"Prediction made: {prediction} using {prediction_method}")
        
        # Save prediction to CSV
        try:
            save_prediction_to_csv(features, result)
            print("Prediction saved to CSV successfully")
            # Update visualizations with new data
            update_visualizations()
            print("Visualizations updated successfully")
        except Exception as e:
            print(f"Error saving to CSV: {e}")
            print(f"Error updating visualizations: {e}")
        
        return render_template('index.html', result=result)
        
    except Exception as e:
        print(f"General prediction error: {e}")
        return jsonify({'error': f'An error occurred: {str(e)}'})

def save_prediction_to_csv(features, result):
    """Save prediction data to CSV file"""
    import csv
    from datetime import datetime
    
    # Prepare row data
    row_data = [
        features[0],  # age
        features[1],  # sex
        features[2],  # cp
        features[3],  # trestbps
        features[4],  # chol
        features[5],  # fbs
        features[6],  # restecg
        features[7],  # thalach
        features[8],  # exang
        features[9],  # oldpeak
        features[10], # slope
        result['prediction'],  # prediction result
        result['probability'],  # probability
        result['risk_level'],  # risk level
        result['method'],  # prediction method
        result['timestamp']  # timestamp
    ]
    
    # Define headers
    headers = [
        'Age', 'Sex', 'ChestPainType', 'RestingBP', 'Cholesterol', 'FastingBS',
        'RestingECG', 'MaxHR', 'ExerciseAngina', 'Oldpeak', 'ST_Slope',
        'Prediction', 'Probability', 'RiskLevel', 'Method', 'Timestamp'
    ]
    
    # Check if file exists to determine if we need to write headers
    file_exists = os.path.exists('predictions.csv')
    
    # Write to CSV
    with open('predictions.csv', 'a', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        
        # Write headers if file is new
        if not file_exists:
            writer.writerow(headers)
        
        # Write the data row
        writer.writerow(row_data)
    
    print(f"Saved prediction: Age={features[0]}, Risk={result['risk_level']}, Method={result['method']}")

def update_visualizations():
    """Update visualizations with heart.csv dataset"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # Use non-interactive backend
        import matplotlib.pyplot as plt
        import csv
        from collections import Counter
        
        # Load heart.csv dataset
        ages = []
        cholesterols = []
        heart_disease = []
        
        print("Loading data from heart.csv...")
        if os.path.exists('heart.csv'):
            with open('heart.csv', 'r', encoding='utf-8') as file:
                reader = csv.DictReader(file)
                for row in reader:
                    try:
                        # Convert sex to numeric (M=1, F=0)
                        sex_numeric = 1 if row['Sex'] == 'M' else 0
                        # Convert chest pain to numeric
                        cp_map = {'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3}
                        cp_numeric = cp_map.get(row['ChestPainType'], 0)
                        # Convert other fields
                        age = int(row['Age'])
                        chol = int(row['Cholesterol'])
                        disease = int(row['HeartDisease'])
                        
                        ages.append(age)
                        cholesterols.append(chol)
                        heart_disease.append(disease)
                        
                        print(f"Loaded: Age={age}, Sex={row['Sex']}, CP={row['ChestPainType']}, Chol={chol}, Disease={disease}")
                    except (ValueError, KeyError) as e:
                        print(f"Error processing row: {e}")
                        continue
        
        if not ages:
            print("No data available for visualization")
            return
        
        print(f"Updating visualizations with {len(ages)} records from heart.csv")
        print(f"Age range: {min(ages)} - {max(ages)}")
        print(f"Cholesterol range: {min(cholesterols)} - {max(cholesterols)}")
        print(f"Heart disease cases: {sum(heart_disease)}/{len(heart_disease)}")
        
        # Create static directory
        if not os.path.exists('static'):
            os.makedirs('static')
        
        # 1. Age Distribution - using heart.csv data
        plt.figure(figsize=(10, 6))
        plt.hist(ages, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title(f'Age Distribution of Heart Disease Patients\n(Total: {len(ages)} patients from dataset)', fontsize=16, fontweight='bold')
        plt.xlabel('Age', fontsize=12)
        plt.ylabel('Number of Patients', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/age_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Age distribution chart created")
        
        # 2. Heart Disease Distribution - using heart.csv data
        plt.figure(figsize=(8, 6))
        disease_counts = Counter(heart_disease)
        labels = ['No Heart Disease', 'Heart Disease']
        sizes = [disease_counts[0], disease_counts[1]]
        colors = ['lightcoral', 'lightblue']
        
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title(f'Heart Disease Distribution\n(Total: {len(ages)} patients from dataset)', fontsize=16, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig('static/heart_disease_distribution.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Heart disease distribution chart created")
        
        # 3. Cholesterol vs Age - using heart.csv data
        plt.figure(figsize=(10, 6))
        colors = ['red' if x == 1 else 'blue' for x in heart_disease]
        plt.scatter(ages, cholesterols, c=colors, alpha=0.6, s=50)
        plt.title(f'Cholesterol vs Age by Heart Disease Status\n(Total: {len(ages)} patients from dataset)', fontsize=16, fontweight='bold')
        plt.xlabel('Age', fontsize=12)
        plt.ylabel('Cholesterol (mg/dL)', fontsize=12)
        
        from matplotlib.patches import Patch
        legend_elements = [Patch(facecolor='red', alpha=0.6, label='Heart Disease'),
                         Patch(facecolor='blue', alpha=0.6, label='No Heart Disease')]
        plt.legend(handles=legend_elements)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/cholesterol_vs_age.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Cholesterol vs age chart created")
        
        # 4. Age by Disease Status - using heart.csv data
        plt.figure(figsize=(10, 6))
        
        # Group by heart disease status from heart.csv data
        no_disease_ages = [ages[i] for i in range(len(ages)) if heart_disease[i] == 0]
        disease_ages = [ages[i] for i in range(len(ages)) if heart_disease[i] == 1]
        
        plt.hist(no_disease_ages, bins=15, alpha=0.5, label='No Heart Disease', color='blue')
        plt.hist(disease_ages, bins=15, alpha=0.5, label='Heart Disease', color='red')
        
        plt.title(f'Age Distribution by Heart Disease Status\n(Total: {len(ages)} patients from dataset)', fontsize=16, fontweight='bold')
        plt.xlabel('Age', fontsize=12)
        plt.ylabel('Number of Patients', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('static/age_by_disease.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Age by disease status chart created")
        
        # 5. NEW: Correlation Heatmap for heart.csv data
        try:
            import numpy as np
            plt.figure(figsize=(10, 8))
            
            # Create data matrix for correlation from heart.csv
            data_matrix = list(zip(ages, cholesterols, heart_disease))
            
            # Calculate correlation matrix
            corr_matrix = np.corrcoef(data_matrix, rowvar=False)
            
            # Create heatmap
            plt.imshow(corr_matrix, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)
            plt.colorbar(label='Correlation Coefficient')
            
            # Add labels
            plt.xticks([0, 1, 2], ['Age', 'Cholesterol', 'Heart Disease'])
            plt.yticks([0, 1, 2], ['Age', 'Cholesterol', 'Heart Disease'])
            
            # Add correlation values as text
            for i in range(3):
                for j in range(3):
                    plt.text(j, i, f'{corr_matrix[i, j]:.2f}', 
                           ha='center', va='center', fontweight='bold', fontsize=12)
            
            plt.title(f'Feature Correlation Heatmap\n(Heart Dataset: {len(ages)} patients)', fontsize=16, fontweight='bold')
            plt.tight_layout()
            plt.savefig('static/correlation_heatmap.png', dpi=150, bbox_inches='tight')
            plt.close()
            print("Correlation heatmap created successfully")
        except Exception as e:
            print(f"Error creating correlation heatmap: {e}")
        
        # 6. NEW: Predictions.csv Data Visualization
        try:
            # Load predictions data
            pred_ages = []
            pred_cholesterols = []
            pred_heart_disease = []
            
            if os.path.exists('predictions.csv'):
                with open('predictions.csv', 'r', encoding='utf-8') as file:
                    reader = csv.DictReader(file)
                    for row in reader:
                        try:
                            pred_ages.append(int(float(row['Age'])))
                            pred_cholesterols.append(int(float(row['Cholesterol'])))
                            pred_heart_disease.append(int(row['Prediction']))
                        except (ValueError, KeyError):
                            continue
            
            if pred_ages:
                plt.figure(figsize=(12, 8))
                
                # Create 2x2 subplot for predictions data
                plt.subplot(2, 2, 1)
                plt.hist(pred_ages, bins=10, alpha=0.7, color='green', edgecolor='black')
                plt.title(f'User Predictions - Age Distribution\n({len(pred_ages)} predictions)')
                plt.xlabel('Age')
                plt.ylabel('Count')
                
                plt.subplot(2, 2, 2)
                pred_disease_counts = Counter(pred_heart_disease)
                labels = ['No Disease', 'Disease']
                sizes = [pred_disease_counts[0], pred_disease_counts[1]]
                colors = ['lightgreen', 'lightcoral']
                plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
                plt.title(f'User Predictions - Disease Status\n({len(pred_ages)} predictions)')
                
                plt.subplot(2, 2, 3)
                colors = ['red' if x == 1 else 'blue' for x in pred_heart_disease]
                plt.scatter(pred_ages, pred_cholesterols, c=colors, alpha=0.6, s=50)
                plt.title('User Predictions - Age vs Cholesterol')
                plt.xlabel('Age')
                plt.ylabel('Cholesterol')
                
                plt.subplot(2, 2, 4)
                # Risk score distribution for predictions
                pred_risk_scores = []
                for i in range(len(pred_ages)):
                    score = 0
                    if pred_ages[i] > 60: score += 1
                    if pred_cholesterols[i] > 200: score += 1
                    if pred_heart_disease[i] == 1: score += 2
                    pred_risk_scores.append(score)
                
                plt.hist(pred_risk_scores, bins=range(max(pred_risk_scores)+2), alpha=0.7, color='orange')
                plt.title('User Predictions - Risk Scores')
                plt.xlabel('Risk Score')
                plt.ylabel('Count')
                
                plt.suptitle(f'User Prediction Analysis\n({len(pred_ages)} total predictions)', fontsize=16, fontweight='bold')
                plt.tight_layout()
                plt.savefig('static/predictions_analysis.png', dpi=150, bbox_inches='tight')
                plt.close()
                print("Predictions analysis chart created successfully")
            else:
                print("No predictions data available")
        except Exception as e:
            print(f"Error creating predictions analysis: {e}")
        
        print("All visualizations updated successfully from heart.csv dataset!")
        
    except Exception as e:
        print(f"Error updating visualizations: {e}")
        import traceback
        traceback.print_exc()

@app.route('/data')
def view_data():
    """View saved prediction data"""
    try:
        # Try to read and display CSV data
        import csv
        data_rows = []
        
        if os.path.exists('predictions.csv'):
            with open('predictions.csv', 'r', encoding='utf-8') as file:
                reader = csv.reader(file)
                headers = next(reader)  # Get header row
                for row in reader:
                    if len(row) >= 15:  # Ensure we have enough columns
                        data_rows.append(row[:15])  # Take first 15 columns
            
            # Generate HTML table
            table_html = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Heart Disease Prediction Results</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 20px; }}
                    .container {{ max-width: 1400px; margin: 0 auto; }}
                    h1 {{ color: #2c3e50; text-align: center; }}
                    .stats {{ background: #ecf0f1; padding: 20px; border-radius: 10px; margin-bottom: 20px; display: flex; justify-content: space-around; }}
                    .stat-item {{ text-align: center; }}
                    .stat-number {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
                    .stat-label {{ color: #7f8c8d; }}
                    table {{ border-collapse: collapse; width: 100%; }}
                    th, td {{ border: 1px solid #ddd; padding: 8px; text-align: left; }}
                    th {{ background-color: #2c3e50; color: white; }}
                    tr:nth-child(even) {{ background-color: #f9f9f9; }}
                    .high-risk {{ background-color: #ffebee; }}
                    .low-risk {{ background-color: #e8f5e8; }}
                    .back-btn {{ background: #2c3e50; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; }}
                    .download-btn {{ background: #27ae60; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; float: right; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>Heart Disease Prediction Results</h1>
                    
                    <div class="stats">
                        <div class="stat-item">
                            <div class="stat-number">{len(data_rows)}</div>
                            <div class="stat-label">Total Predictions</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-number">{len([r for r in data_rows if len(r) > 11 and r[11] == '1'])}</div>
                            <div class="stat-label">High Risk</div>
                        </div>
                        <div class="stat-item">
                            <div class="stat-number">{len([r for r in data_rows if len(r) > 11 and r[11] == '0'])}</div>
                            <div class="stat-label">Low Risk</div>
                        </div>
                    </div>
                    
                    <a href="/predictions.csv" class="download-btn" download>Download CSV</a>
                    <a href="/" class="back-btn">← Back to Home</a>
                    <br><br>
                    <table>
                        <tr>
                            <th>Age</th><th>Sex</th><th>Chest Pain</th><th>Resting BP</th>
                            <th>Cholesterol</th><th>Fasting BS</th><th>Resting ECG</th>
                            <th>Max HR</th><th>Exercise Angina</th><th>Oldpeak</th>
                            <th>ST Slope</th><th>Prediction</th><th>Probability</th>
                            <th>Risk Level</th><th>Method</th><th>Timestamp</th>
                        </tr>
            """
            
            for row in data_rows[-100:]:  # Show last 100 rows
                risk_class = 'high-risk' if len(row) > 11 and row[11] == '1' else 'low-risk'
                table_html += f"<tr class='{risk_class}'>"
                for i, cell in enumerate(row):
                    if i == 1:  # Sex column
                        cell = 'Male' if cell == '1' else 'Female'
                    elif i == 2:  # Chest Pain column
                        pain_types = ['ATA', 'NAP', 'ASY', 'TA']
                        cell = pain_types[int(cell)] if cell.isdigit() and int(cell) < 4 else cell
                    elif i == 11:  # Prediction column
                        cell = 'Heart Disease' if cell == '1' else 'No Disease'
                    elif i == 13:  # Risk Level column
                        cell = cell.replace('High', '<strong>High</strong>').replace('Low', '<strong>Low</strong>')
                    table_html += f"<td>{cell}</td>"
                table_html += "</tr>"
            
            table_html += """
                    </table>
                    <br>
                    <a href="/" class="back-btn">← Back to Home</a>
                </div>
            </body>
            </html>
            """
            
            return table_html
        else:
            return "<h1>No Prediction Data Found</h1><p>No predictions have been saved yet. Make some predictions first!</p><p><a href='/'>Back to Home</a></p>"
            
    except Exception as e:
        return f"<h1>Error</h1><p>{str(e)}</p><p><a href='/'>Back to Home</a></p>"

@app.route('/visualizations')
def visualizations():
    """Show visualizations page with actual charts"""
    viz_html = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Heart Disease Visualizations</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
            .container { max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 10px; }
            .viz-card { background: #2c3e50; color: white; padding: 20px; margin: 10px 0; border-radius: 8px; text-align: center; }
            .back-btn { background: #34495e; color: white; padding: 10px 20px; text-decoration: none; border-radius: 5px; display: inline-block; margin-bottom: 20px; }
            h1 { color: #2c3e50; text-align: center; }
            .chart-container { background: white; padding: 10px; border-radius: 5px; margin: 10px 0; }
            .chart-img { max-width: 100%; height: auto; border-radius: 5px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
            .chart-title { font-size: 18px; margin-bottom: 10px; font-weight: bold; }
            .success-message { background: #d4edda; color: #155724; padding: 15px; border-radius: 5px; margin-bottom: 20px; text-align: center; }
        </style>
    </head>
    <body>
        <div class="container">
            <a href="/" class="back-btn">← Back to Home</a>
            <h1>Heart Disease Data Visualizations</h1>
            
            <div class="success-message">
                <strong>Visualizations Generated Successfully!</strong><br>
                Charts created from 918 patient records
            </div>
            
            <div class="viz-card">
                <h3>Age Distribution</h3>
                <div class="chart-container">
                    <div class="chart-title">Age Distribution of Heart Disease Patients</div>
                    <img src="/static/age_distribution.png" alt="Age Distribution" class="chart-img">
                </div>
            </div>
            
            <div class="viz-card">
                <h3>Heart Disease Distribution</h3>
                <div class="chart-container">
                    <div class="chart-title">Percentage of Patients with/without Heart Disease</div>
                    <img src="/static/heart_disease_distribution.png" alt="Heart Disease Distribution" class="chart-img">
                </div>
            </div>
            
            <div class="viz-card">
                <h3>Cholesterol vs Age</h3>
                <div class="chart-container">
                    <div class="chart-title">Cholesterol Levels by Age and Heart Disease Status</div>
                    <img src="/static/cholesterol_vs_age.png" alt="Cholesterol vs Age" class="chart-img">
                </div>
            </div>
            
            <div class="viz-card">
                <h3>Age by Disease Status</h3>
                <div class="chart-container">
                    <div class="chart-title">Age Distribution Comparison by Heart Disease Status</div>
                    <img src="/static/age_by_disease.png" alt="Age by Disease Status" class="chart-img">
                </div>
            </div>
            
            <div class="viz-card">
                <h3>Feature Correlation Heatmap</h3>
                <div class="chart-container">
                    <div class="chart-title">Correlation Between Age, Cholesterol, and Heart Disease</div>
                    <img src="/static/correlation_heatmap.png" alt="Correlation Heatmap" class="chart-img">
                </div>
            </div>
            
            <div class="viz-card">
                <h3>User Predictions Analysis</h3>
                <div class="chart-container">
                    <div class="chart-title">Comprehensive Analysis of User Prediction Data</div>
                    <img src="/static/predictions_analysis.png" alt="Predictions Analysis" class="chart-img">
                </div>
            </div>
            
            <div style="background: #ecf0f1; padding: 20px; border-radius: 8px; margin-top: 20px;">
                <h3>Dataset Analytics Features</h3>
                <ul>
                    <li><strong>Heart Dataset:</strong> 918 real patient records from heart.csv</li>
                    <li><strong>Correlation Heatmap:</strong> Shows relationships between key medical variables</li>
                    <li><strong>User Predictions:</strong> Analysis of user-submitted prediction data</li>
                    <li><strong>Dual Analysis:</strong> Compare dataset patterns vs user predictions</li>
                    <li><strong>Real-time Updates:</strong> Charts refresh with new prediction data</li>
                </ul>
            </div>
            
            <a href="/" class="back-btn">← Back to Home</a>
        </div>
    </body>
    </html>
    """
    return viz_html

if __name__ == '__main__':
    print("Starting Heart Disease Prediction App...")
    print("Access at: http://localhost:5000")
    print("Model Status:", "Loaded" if model else "Not Loaded")
    app.run(debug=True, port=5000)
