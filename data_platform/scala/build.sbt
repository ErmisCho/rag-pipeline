// Scala 2.13 = the scala-library inside pyspark 4.1.1's jars (SCALA_VERSION below is checked against it).
// Spark and Delta are "provided": spark-submit supplies them, so `sbt package` (thin jar) is enough.
// If a non-provided runtime dependency is ever added, switch to the assembly plugin.
name := "silver-videos"
version := "0.1.0"
scalaVersion := "2.13.17"
libraryDependencies ++= Seq(
  "org.apache.spark" %% "spark-sql" % "4.1.1" % "provided",
  "io.delta" %% "delta-spark" % "4.2.0" % "provided",
  "org.scalatest" %% "scalatest" % "3.2.19" % Test
)
Test / fork := true
Test / javaOptions ++= Seq(
  "--add-opens=java.base/java.lang=ALL-UNNAMED", "--add-opens=java.base/java.nio=ALL-UNNAMED",
  "--add-opens=java.base/sun.nio.ch=ALL-UNNAMED", "--add-opens=java.base/java.util=ALL-UNNAMED")
