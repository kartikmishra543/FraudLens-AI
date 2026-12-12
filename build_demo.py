from pathlib import Path
root=Path(__file__).parent
html=(root/'dashboard_template.html').read_text().replace('__MODEL_DATA__',(root/'model_data.json').read_text())
(root/'index.html').write_text(html)
