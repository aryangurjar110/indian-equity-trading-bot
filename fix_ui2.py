with open('D:\\Trading\\frontend\\trading_dashboard.html', 'r') as f:
    content = f.read()

# Replace the updateUI function ending - handle different line endings
old = content[content.find('// Update KPI Labels'):content.rfind('</html>') + 7]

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
    print('Trying alternative...')
    # Try with \r\n
    old_rn = old.replace('\n', '\r\n')
    if old_rn in content:
        content = content.replace(old_rn, new.replace('\n', '\r\n'))
        with open('D:\\Trading\\frontend\\trading_dashboard.html', 'w') as f:
            f.write(content)
        print('Replaced with CRLF')
    else:
        # Direct string manipulation
        start = content.find('// Update KPI Labels')
        end = content.rfind('</html>') + 7
        content = content[:start] + new
        with open('D:\\Trading\\frontend\\trading_dashboard.html', 'w') as f:
            f.write(content)
        print('Direct replacement done')