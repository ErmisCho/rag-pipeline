# Spark + Delta pinned to Microsoft Fabric Runtime 2.0 (Spark 4.1, Delta 4.2, Python 3.13, Java 21),
# so the same jobs run locally, in CI and in Fabric.
# Build stage: runs the Scala rule tests, then packages the silver job (JDK 21 like the runtime).
FROM sbtscala/scala-sbt:eclipse-temurin-21.0.13_9_1.13.1_2.13.18 AS silver-build
WORKDIR /build
COPY scala/build.sbt .
COPY scala/project/ ./project/
RUN sbt update Compile/scalaCompilerBridgeBinaryJar
COPY scala/src/ ./src/
RUN sbt test package && cp target/scala-2.13/silver-videos_2.13-0.1.0.jar /silver-videos.jar

FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends openjdk-21-jre-headless procps \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY spark.py .
# Fetch the Delta and Postgres JDBC jars at build time, so runs need no network.
RUN python -c "import spark; spark.session('warmup').stop()"
COPY . .
# Outside /app, so the test service's ./:/app mount doesn't hide it.
COPY --from=silver-build /silver-videos.jar /opt/silver/silver-videos.jar
