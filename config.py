import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================
# OPENAI API CONFIGURATION
# ============================================

# Get API key from environment variable
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

# Auto-disable if no key is set
USE_OPENAI = bool(OPENAI_API_KEY and OPENAI_API_KEY.strip())

if not USE_OPENAI:
    print("⚠️  OpenAI API key not found. AI explanations disabled.")
    print("💡 To enable: Create .env file with OPENAI_API_KEY=your-key")

# ============================================
# OPENAI SETTINGS
# ============================================

OPENAI_MODEL = "gpt-4o-mini"  # Faster and cheaper, or use "gpt-4o"
OPENAI_MAX_TOKENS = 1000      # Maximum length of explanation
OPENAI_TEMPERATURE = 0.7      # Creativity (0.0 = focused, 1.0 = creative)

# ============================================
# VISUALIZATION SETTINGS
# ============================================

# Color scheme - Modern and attractive
COLORS = {
    'primary': '#667eea',           # Purple-blue
    'secondary': '#764ba2',         # Deep purple
    'accent': '#f093fb',            # Pink
    'histogram': '#4facfe',         # Bright blue
    'fit_line': '#fa709a',          # Coral pink
    'background': '#ffffff',        # White
    'text': '#2d3748',              # Dark gray
    'grid': '#e2e8f0'               # Light gray
}

# Chart style
CHART_STYLE = 'seaborn-v0_8-darkgrid'
FIGURE_SIZE = (14, 7)
DPI = 100

# Animation settings
ENABLE_ANIMATIONS = True
ANIMATION_DURATION = 1000  # milliseconds

# ============================================
# APPLICATION SETTINGS
# ============================================

# Minimum data points required
MIN_DATA_POINTS = 10

# Maximum file size (in MB)
MAX_FILE_SIZE_MB = 100

# Supported file formats
SUPPORTED_FORMATS = ['csv', 'xlsx', 'xls']

# Number of top distributions to show in comparison
TOP_DISTRIBUTIONS_COUNT = 5

# ============================================
# PROMPT TEMPLATES FOR OPENAI
# ============================================

EXPLANATION_PROMPT = """
You are a friendly statistics expert explaining to someone why their data follows a specific distribution.

Distribution: {distribution_name}
Distribution Type: {distribution_type}
Parameters: {parameters}
Goodness of Fit Score: {fit_score}

Data Statistics:
- Mean: {mean}
- Standard Deviation: {std}
- Min: {min_val}
- Max: {max_val}
- Sample Size: {sample_size}

Please provide:
1. A clear, friendly explanation of why this data follows the {distribution_name} distribution
2. Real-world context and examples
3. What this means for the user's data
4. Key characteristics of this distribution
5. Practical insights they can use

Keep the explanation conversational, easy to understand, and about 200-300 words.
Use simple language - avoid heavy jargon.
"""

# ============================================
# STYLE CUSTOMIZATION
# ============================================

# Streamlit theme colors (optional - affects UI)
STREAMLIT_THEME = {
    'primaryColor': '#667eea',
    'backgroundColor': '#ffffff',
    'secondaryBackgroundColor': '#f0f2f6',
    'textColor': '#262730',
    'font': 'sans-serif'
}