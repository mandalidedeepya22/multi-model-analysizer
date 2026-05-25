# 🚀 Deployment Guide for AI Document Analyzer

## ⚠️ Important: Vercel Limitations

**Vercel is NOT recommended for Streamlit applications** because:
- Vercel is designed for frontend/Node.js apps, not Python
- Limited Python runtime support
- Heavy dependencies (PyTorch, OpenCV, Transformers) may not work
- No persistent storage for databases and uploaded files
- Function timeout limitations (max 60 seconds)

## ✅ Recommended Deployment Platforms

### 1. **Streamlit Cloud** (Easiest & Free)
**Best for:** Quick deployment, free tier, built-in Streamlit support

**Steps:**
1. Push your code to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click "New app"
4. Connect your GitHub repository
5. Set the main file path to `app.py`
6. Add environment variables in Streamlit Cloud settings:
   - `OPEN_AI_API_KEY`
   - `OPEN_AI_API_BASE`
7. Deploy!

**Advantages:**
- ✅ Free tier available
- ✅ Built-in Streamlit support
- ✅ Automatic HTTPS
- ✅ Easy environment variable management
- ✅ No Docker required

**Limitations:**
- ⚠️ Limited CPU/RAM on free tier
- ⚠️ Public repositories only (for free tier)
- ⚠️ No persistent storage (use external databases)

---

### 2. **Railway.app** (Recommended for Production)
**Best for:** Production deployment, persistent storage, easy scaling

**Steps:**
1. Push your code to GitHub
2. Go to [railway.app](https://railway.app)
3. Click "New Project" → "Deploy from GitHub repo"
4. Select your repository
5. Railway will auto-detect Dockerfile and build
6. Add environment variables:
   - `OPEN_AI_API_KEY`
   - `OPEN_AI_API_BASE`
7. Deploy!

**Advantages:**
- ✅ Docker support
- ✅ Persistent storage
- ✅ Easy scaling
- ✅ $5 free credit
- ✅ Automatic HTTPS

---

### 3. **Heroku** (Classic Choice)
**Best for:** Traditional PaaS deployment

**Steps:**
1. Install Heroku CLI
2. Create a `Procfile` in your project root:
   ```
   web: streamlit run app.py --server.port=$PORT --server.address=0.0.0.0
   ```
3. Login to Heroku:
   ```bash
   heroku login
   ```
4. Create a new app:
   ```bash
   heroku create your-app-name
   ```
5. Add buildpacks:
   ```bash
   heroku buildpacks:add heroku/python
   heroku buildpacks:add --index 2 https://github.com/heroku/heroku-buildpack-apt
   ```
6. Set environment variables:
   ```bash
   heroku config:set OPEN_AI_API_KEY=your-key
   heroku config:set OPEN_AI_API_BASE=https://api.openai.com/v1
   ```
7. Deploy:
   ```bash
   git push heroku main
   ```

**Advantages:**
- ✅ Well-documented
- ✅ Easy to use
- ✅ Good for Python apps
- ✅ Free tier available (with limitations)

**Limitations:**
- ⚠️ Free tier has sleep hours
- ⚠️ Ephemeral filesystem

---

### 4. **Google Cloud Run** (Scalable & Cost-Effective)
**Best for:** Production, auto-scaling, cost optimization

**Steps:**
1. Build and push Docker image:
   ```bash
   gcloud auth configure-docker
   docker build -t gcr.io/your-project/ai-document-analyzer .
   docker push gcr.io/your-project/ai-document-analyzer
   ```
2. Deploy to Cloud Run:
   ```bash
   gcloud run deploy ai-document-analyzer \
     --image gcr.io/your-project/ai-document-analyzer \
     --platform managed \
     --region us-central1 \
     --allow-unauthenticated \
     --set-env-vars OPEN_AI_API_KEY=your-key,OPEN_AI_API_BASE=https://api.openai.com/v1
   ```

**Advantages:**
- ✅ Auto-scaling
- ✅ Pay-per-use
- ✅ Built-in HTTPS
- ✅ Persistent storage options

---

### 5. **AWS ECS/Fargate** (Enterprise-Grade)
**Best for:** Enterprise deployments, full control

**Steps:**
1. Create ECR repository and push Docker image
2. Create ECS task definition
3. Create ECS service with Fargate
4. Configure load balancer
5. Set environment variables in task definition

**Advantages:**
- ✅ Full control
- ✅ Enterprise-grade
- ✅ Highly scalable
- ✅ Integration with AWS services

**Limitations:**
- ⚠️ More complex setup
- ⚠️ Higher learning curve

---

## 🔧 Pre-Deployment Checklist

### 1. **Environment Variables**
Make sure to set these in your deployment platform:
```env
OPEN_AI_API_KEY=your-openai-api-key
OPEN_AI_API_BASE=https://api.openai.com/v1
STREAMLIT_SERVER_PORT=8501
STREAMLIT_SERVER_ADDRESS=0.0.0.0
STREAMLIT_SERVER_HEADLESS=true
```

### 2. **Database Configuration**
For production, consider using PostgreSQL instead of SQLite:
- Update `database/db.py` to use PostgreSQL
- Set database connection string as environment variable

### 3. **File Storage**
For uploaded files and reports:
- Use cloud storage (S3, Google Cloud Storage, Azure Blob)
- Or mount persistent volumes

### 4. **Security**
- Use strong passwords for user authentication
- Enable HTTPS
- Set proper CORS headers
- Validate all file uploads
- Use environment variables for sensitive data

### 5. **Performance Optimization**
- Enable caching in Streamlit
- Use GPU acceleration if available
- Implement request queuing for long-running tasks
- Set appropriate timeout values

---

## 📝 If You Must Use Vercel

If you're committed to using Vercel, here's what you need to know:

### Limitations:
- ❌ Max function duration: 60 seconds (your AI processing will timeout)
- ❌ No persistent storage
- ❌ Limited Python package support
- ❌ Heavy dependencies may fail to install
- ❌ Not designed for Streamlit

### Workarounds:
1. **Split into frontend + backend:**
   - Frontend: Next.js on Vercel
   - Backend: Python API on Railway/Heroku/Cloud Run

2. **Use Vercel Serverless Functions:**
   - Create API routes for document processing
   - Use external storage for files
   - Implement async processing with webhooks

3. **Optimize for Vercel:**
   - Reduce dependencies
   - Use lighter models
   - Implement streaming responses
   - Use external databases

---

## 🐛 Troubleshooting

### Build Fails
1. Check `requirements.txt` for incompatible packages
2. Ensure all system dependencies are installed in Dockerfile
3. Check build logs for specific errors

### App Won't Start
1. Verify environment variables are set
2. Check port configuration
3. Ensure database is accessible
4. Review application logs

### Timeouts
1. Increase function timeout (if platform allows)
2. Implement async processing
3. Use background jobs for long-running tasks
4. Consider splitting into microservices

### Memory Issues
1. Reduce model sizes
2. Implement batching
3. Use external processing services
4. Increase memory allocation (if possible)

---

## 🎯 Recommended Solution

**For your Streamlit AI Document Analyzer, I recommend:**

1. **For Testing/Demo:** Use **Streamlit Cloud** (free, easiest)
2. **For Production:** Use **Railway.app** or **Google Cloud Run** (Docker support, persistent storage)
3. **For Enterprise:** Use **AWS ECS/Fargate** or **Azure App Service**

**Avoid Vercel** for this type of application unless you're willing to completely restructure it into a frontend + backend architecture.

---

## 📞 Need Help?

If you encounter issues:
1. Check the platform's documentation
2. Review application logs
3. Test locally with Docker first
4. Ensure all dependencies are properly configured

Good luck with your deployment! 🚀