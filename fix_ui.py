with open('D:\\Trading\\frontend\\trading_dashboard.html', 'r') as f:
    content = f.read()

# Replace the updateUI function ending
old = """      // Update KPI Labels
      const growwStatus = document.getElementById('groww-card-status');
      if (isGroww) {
        growwStatus.innerHTML = '<span>LIVE</span>';
        growwStatus.className = 'status-pill live';
      } else {
        growwStatus.innerHTML = '<span>NOT LINKED</span>';
        growwStatus.className = 'status-pill paper';
      }
    }
  }
</script>
</body>
</html>"""

new = """      // Update KPI Labels
      const growwStatus = document.getElementById('groww-card-status');
      if (isGroww) {
        growwStatus.innerHTML = '<span class="status-pill live">VERIFIED</span>';
      } else {
        growwStatus.innerHTML = '<span class="status-pill paper">NOT LINKED</span>';
      }

      // Update footer
      setText('server-ip', data.server_ip || '—');
      setText('footer-status', isLive ? 'Live Execution' : 'Paper Simulation');
    }
  }
</script>
</body>
</html>"""

if old in content:
    content = content.replace(old, new)
    with open('D:\\Trading\\frontend\\trading_dashboard.html', 'w') as f:
        f.write(content)
    print('Replaced successfully')
else:
    print('Not found - checking...')
    idx = content.find('// Update KPI Labels')
    if idx != -1:
        print(repr(content[idx:idx+600]))