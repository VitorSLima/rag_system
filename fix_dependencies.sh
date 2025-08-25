#!/bin/bash

# Script to fix dependency issues that cause segmentation faults
# This script will uninstall problematic packages and reinstall clean dependencies

echo "🔧 Fixing RAG system dependencies..."

# Uninstall potentially problematic packages
echo "📦 Uninstalling potentially problematic packages..."
pip uninstall -y FlagEmbedding torch torchvision torchaudio 2>/dev/null || true

# Reinstall core dependencies
echo "📦 Reinstalling core dependencies..."
pip install -r requirements.txt

echo "✅ Dependencies fixed!"
echo ""
echo "📝 Notes:"
echo "- Reranker functionality has been disabled by default"
echo "- If you need reranker, install FlagEmbedding manually:"
echo "  pip install FlagEmbedding torch"
echo "- The app should now run without segmentation faults"
echo ""
echo "🚀 You can now run: make run"
