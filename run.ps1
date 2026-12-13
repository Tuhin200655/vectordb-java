New-Item -ItemType Directory -Force -Path "out" | Out-Null
$sources = Get-ChildItem -Recurse -Filter "*.java" -Path "src\main\java" | ForEach-Object { $_.FullName }
javac -d out $sources
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
java -cp out com.vectordb.Main @args
