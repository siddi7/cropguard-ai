# CropGuard AI: AI-powered Agricultural Monitoring

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

CropGuard AI is an advanced agricultural monitoring platform that leverages hyperspectral imaging and deep learning to monitor crop health, soil conditions, and pest risks in real-time.

## Features

- **Hyperspectral Imaging Analysis**: Process and analyze hyperspectral data for precise crop monitoring
- **Real-time Monitoring**: Continuous field monitoring with automated alerts
- **Multi-Agent System**: Distributed system for scalable field monitoring
- **AI-Powered Insights**: Deep learning models for disease detection and yield prediction
- **Interactive Dashboard**: Web-based interface for data visualization and management

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yourusername/cropguard-ai.git
   cd cropguard-ai
   ```

2. **Create and activate a virtual environment**:
   ```bash
   # Windows
   python -m venv venv
   .\venv\Scripts\activate
   
   # Linux/MacOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables**:
   Create a `.env` file in the root directory with the following variables:
   ```env
   # Database
   DATABASE_URL=postgresql://user:password@localhost:5432/cropguard
   
   # API Settings
   API_HOST=0.0.0.0
   API_PORT=8000
   DEBUG=True
   
   # Authentication
   SECRET_KEY=your-secret-key
   ALGORITHM=HS256
   ACCESS_TOKEN_EXPIRE_MINUTES=1440
   ```

## Project Structure

```
.
├── app/                    # FastAPI application
│   ├── api/               # API endpoints
│   ├── core/              # Core application logic
│   ├── models/            # Database models
│   └── main.py            # Application entry point
├── config/                # Configuration files
│   └── hsvit_config.py    # HSViT model configuration
├── ml/                    # Machine learning components
│   ├── data/              # Data loading and preprocessing
│   ├── models/            # Model architectures
│   ├── metrics/           # Evaluation metrics
│   └── utils/             # Utility functions
├── tests/                 # Test files
├── .gitignore             # Git ignore file
├── requirements.txt       # Project dependencies
└── README.md              # This file
```

## Usage

### Running the API

```bash
uvicorn app.main:app --reload
```

The API documentation will be available at `http://localhost:8000/docs`.

### Training the Model

1. Prepare your dataset in the following structure:
   ```
   data/
   ├── train/
   │   ├── images/
   │   └── masks/
   ├── val/
   │   ├── images/
   │   └── masks/
   └── test/
       ├── images/
       └── masks/
   ```

2. Update the configuration in `config/hsvit_config.py`

3. Run the training script:
   ```bash
   python -m ml.train
   ```

## Contributing

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Make your changes and commit them: `git commit -m 'Add some feature'`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Submit a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- [PyTorch](https://pytorch.org/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Rasterio](https://rasterio.readthedocs.io/)
- [Albumentations](https://albumentations.ai/)
