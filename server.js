// server.js
const express = require('express');
const fs = require('fs');
const path = require('path');
const app = express();
const PORT = 3000;

app.use(express.json());
app.use(express.static('public'));

// API endpoint to get folder contents
app.post('/api/folder', (req, res) => {
  const folderPath = req.body.folderPath;
  
  if (!folderPath) {
    return res.status(400).json({ error: 'Folder path is required' });
  }

  // Resolve the absolute path
  const absolutePath = path.resolve(folderPath);
  
  // Check if path exists
  if (!fs.existsSync(absolutePath)) {
    return res.status(404).json({ error: 'Folder not found' });
  }

  // Check if it's a directory
  const stats = fs.statSync(absolutePath);
  if (!stats.isDirectory()) {
    return res.status(400).json({ error: 'Path is not a directory' });
  }

  try {
    // Read directory contents
    const items = fs.readdirSync(absolutePath);
    
    // Get detailed info for each item
    const itemDetails = items.map(item => {
      const itemPath = path.join(absolutePath, item);
      const itemStats = fs.statSync(itemPath);
      
      return {
        name: item,
        type: itemStats.isDirectory() ? 'folder' : 'file',
        size: itemStats.isFile() ? itemStats.size : null,
        modified: itemStats.mtime
      };
    });

    res.json({
      path: absolutePath,
      items: itemDetails
    });
  } catch (error) {
    res.status(500).json({ error: 'Error reading folder: ' + error.message });
  }
});

app.listen(PORT, () => {
  console.log(`Server running at http://localhost:${PORT}`);
  console.log('Open your browser and navigate to the URL above');
});