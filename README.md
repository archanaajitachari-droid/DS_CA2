# Heart Disease Prediction System

A comprehensive web application for predicting heart disease using machine learning. The system provides real-time risk assessment with dynamic visualizations based on medical data.

## Features

- **🏥 Medical Risk Assessment**: Predict heart disease risk using patient data
- **📊 Dynamic Visualizations**: Real-time charts and correlation analysis
- **💾 Data Persistence**: Save and analyze prediction history
- **🔥 Correlation Heatmap**: Medical variable relationships
- **📈 User Analytics**: Track prediction patterns and trends

## Quick Start

### Prerequisites
- Python 3.7+
- Flask web framework

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd DS_CA2
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python minimal_app.py
```

4. Open your browser and navigate to:
```
http://localhost:5000
```

## Usage

### Making Predictions
1. Fill out the medical form with patient data
2. Click "Analyze Risk Assessment" 
3. View results with confidence scores and recommendations

### Viewing Analytics
- **Data View**: See all prediction history at `/data`
- **Visualizations**: View charts and analysis at `/visualizations`
- **Download Data**: Export prediction data as CSV

## Dataset

The application uses the `heart.csv` dataset containing 918 patient records with the following features:
- Age, Sex, Chest Pain Type
- Resting Blood Pressure, Cholesterol
- Resting ECG, Maximum Heart Rate
- Exercise Induced Angina, ST Depression
- ST Slope, Heart Disease Status

## Technical Details

### Machine Learning Model
- **Algorithm**: Risk Assessment System
- **Features**: 11 medical parameters
- **Output**: Heart disease probability and risk level

### Visualization Components
- Age distribution analysis
- Heart disease prevalence charts
- Cholesterol vs age correlation
- Feature correlation heatmap
- User prediction analytics

### File Structure
```
DS_CA2/
├── minimal_app.py          # Main Flask application
├── heart.csv              # Medical dataset
├── model.pkl              # Trained model
├── scaler.pkl             # Data scaler
├── predictions.csv        # User prediction history
├── requirements.txt       # Python dependencies
├── static/                # Generated charts and CSS
├── templates/             # HTML templates
└── .gitignore            # Git ignore rules
```

## API Endpoints

- `GET /` - Main prediction form
- `POST /predict` - Submit prediction data
- `GET /data` - View prediction history
- `GET /visualizations` - View analytics charts

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## License

This project is for educational and research purposes.

## Acknowledgments

- Heart disease dataset for medical research
- Flask web framework
- Matplotlib for visualizations
- Medical data science community
