import requests
import html

response = requests.get("https://jsonplaceholder.typicode.com/posts", timeout=10)
response.raise_for_status()      # stops with an error if the server replied 404, 500, etc.
posts = response.json()[:5]      # a list of dictionaries

cards = ""
for post in posts:
    cards += f"""
    <article>
      <h2>{html.escape(post['title'])}</h2>
      <p>{html.escape(post['body'])}</p>
    </article>"""

page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Latest Posts</title>
</head>
<body>
  <h1>Latest Posts</h1>
  {cards}
</body>
</html>"""

with open("posts.html", "w", encoding="utf-8") as f:
    f.write(page)