# 🚀 Deployment Guide for AI Document Analyzer

## ✅ Deploying to Streamlit Cloud (Recommended)

**Streamlit Cloud** is the easiest and most reliable way to deploy your Streamlit application. It's free for public repositories and requires minimal configuration.

### Step-by-Step Deployment Instructions

#### 1. Prepare Your GitHub Repository

Make sure your code is pushed to GitHub:

```bash
git add .
git commit -m "Prepare for Streamlit Cloud deployment"
git push origin main
```

#### 2. Deploy to Streamlit Cloud

1. **Go to [share.streamlit.io](https://share.streamlit.io)**
2. Click **"New app"** (or "Deploy an app" if you're new)
3. **Connect your GitHub account** if you haven't already
4. **Select your repository:** `mandalidedeepya22/multimodelanalysizer`
5. **Configure your app:**
   - **Main file path:** `app.py`
   - **Branch:** `main`
6. Click **"Deploy!"**

#### 3. Configure Environment Variables

After deployment starts, you'll need to add your API keys:

1. In your Streamlit Cloud dashboard, click on your app
2. Go to **"Settings"** → **"Secrets"**
3. Add your secrets in the following format:

```toml
[openai]
api_key = "your-openai-api-key-here"
api_base = "https://api.openai.com/v1"
```

4. Click **"Save"**

The app will automatically redeploy with the new secrets.

#### 4. Access Your Deployed App

Once deployment is complete, you'll receive a URL like:
```
https://your-username-multimodelanalysizer-app-xyz123.streamlit.app
```

### Important Notes for Streamlit Cloud

#### Memory Limitations
- Free tier has **1GB RAM** limit
- Heavy models (transformers, torch) may cause memory issues
- Consider using smaller models or external APIs for production

#### File Storage
- Streamlit Cloud has **ephemeral storage** - files don't persist between sessions
- Use external storage (Google Drive, S3) for uploaded documents
- Database will reset on each deployment

#### Dependencies
- Some packages require system dependencies that may not be available
- If you encounter build errors, you may need to:
  - Use lighter alternatives
  - Create a `packages.txt` file for system dependencies

#### Timeout Limitations
- Free tier has a **30-minute timeout** for inactive sessions
- Paid tiers offer longer timeouts and more resources

### Troubleshooting

#### Build Fails
1. Check the build logs in Streamlit Cloud dashboard
2. Common issues:
   - Missing system dependencies
   - Incompatible package versions
   - Memory limits exceeded during build

#### App Won't Start
1. Verify all required environment variables are set in Secrets
2. Check for import errors in the logs
3. Ensure database files are created properly

#### Performance Issues
1. Use `@st.cache_data` and `@st.cache_resource` for expensive operations
2. Load models only when needed
3. Consider using external APIs for heavy AI processing

---

## 🔄 Alternative Deployment Options

### Railway.app (For Production)

If you need more resources and persistent storage:

1. Go to [railway.app](https://railway.app)
2. Click **"New Project"** → **"Deploy from GitHub repo"**
3. Select your repository
4. Railway will auto-detect your Dockerfile
5. Add environment variables in Railway dashboard
6. Deploy!

**Advantages:**
- More RAM and CPU
- Persistent storage
- Custom domains
- Better for production use

### Heroku

Using the included `Procfile`:

```bash
# Install Heroku CLI
# Login to Heroku
heroku login

# Create app
heroku create your-app-name

# Add buildpacks
heroku buildpacks:add heroku/python
heroku buildpacks:add --index 2 https://github.com/heroku/heroku-buildpack-apt

# Set environment variables
heroku config:set OPEN_AI_API_KEY=your-key

# Deploy
git push heroku main
```

---

## 📋 Pre-Deployment Checklist

### Environment Variables
Make sure to set these in Streamlit Cloud Secrets:

```toml
[openai]
api_key = "your-openai-api-key"
api_base = "https://api.openai.com/v1"
```

### Database Considerations
- Streamlit Cloud uses ephemeral storage
- For persistent data, use an external database:
  - PostgreSQL (Supabase, ElephantSQL)
  - MySQL (PlanetScale, AWS RDS)
  - MongoDB (MongoDB Atlas)

### File Storage
- For uploaded files, use cloud storage:
  - Google Drive API
  - AWS S3
  - Azure Blob Storage

### Security
- Never commit API keys to GitHub
- Use Streamlit Secrets for sensitive data
- Enable HTTPS (automatic on Streamlit Cloud)
- Validate all file uploads

---

## 🎯 Quick Start Summary

1. **Push code to GitHub** ✅
2. **Deploy on Streamlit Cloud** - Go to share.streamlit.io and connect your repo
3. **Add Secrets** - Configure API keys in Streamlit Cloud Settings
4. **Test your app** - Access via the provided URL

That's it! Your AI Document Analyzer is now live! 🎉

---

## 📞 Need Help?

- [Streamlit Community Forum](https://discuss.streamlit.io/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit Cloud Docs](https://docs.streamlit.io/streamlit-cloud)