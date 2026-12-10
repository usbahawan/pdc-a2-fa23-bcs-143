"""Render Jenkins Freestyle job config.xml files (SCM, GitHub hook trigger, credentials, Execute shell).
Usage: python scripts/render_jenkins_jobs.py <github-owner> <out_dir>"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

owner, out = sys.argv[1], Path(sys.argv[2])
repo = f"{owner}/pdc-a2-fa23-bcs-143"
root = Path(__file__).resolve().parent.parent


def job(description, script, trigger):
    trig = ('<com.cloudbees.jenkins.GitHubPushTrigger plugin="github"><spec></spec>'
            '</com.cloudbees.jenkins.GitHubPushTrigger>') if trigger else ""
    binding = lambda cid, u, p: (
        "<org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>"
        f"<credentialsId>{cid}</credentialsId><usernameVariable>{u}</usernameVariable>"
        f"<passwordVariable>{p}</passwordVariable>"
        "</org.jenkinsci.plugins.credentialsbinding.impl.UsernamePasswordMultiBinding>")
    return f"""<?xml version='1.1' encoding='UTF-8'?>
<project>
  <description>{escape(description)}</description>
  <keepDependencies>false</keepDependencies>
  <properties>
    <com.coravy.hudson.plugins.github.GithubProjectProperty plugin="github">
      <projectUrl>https://github.com/{repo}/</projectUrl>
      <displayName>pdc-a2-fa23-bcs-143</displayName>
    </com.coravy.hudson.plugins.github.GithubProjectProperty>
  </properties>
  <scm class="hudson.plugins.git.GitSCM" plugin="git">
    <configVersion>2</configVersion>
    <userRemoteConfigs>
      <hudson.plugins.git.UserRemoteConfig>
        <url>git@github.com:{repo}.git</url>
      </hudson.plugins.git.UserRemoteConfig>
    </userRemoteConfigs>
    <branches><hudson.plugins.git.BranchSpec><name>*/main</name></hudson.plugins.git.BranchSpec></branches>
    <doGenerateSubmoduleConfigurations>false</doGenerateSubmoduleConfigurations>
    <submoduleCfg class="empty-list"/>
    <extensions/>
  </scm>
  <canRoam>true</canRoam>
  <disabled>false</disabled>
  <blockBuildWhenDownstreamBuilding>false</blockBuildWhenDownstreamBuilding>
  <blockBuildWhenUpstreamBuilding>false</blockBuildWhenUpstreamBuilding>
  <triggers>{trig}</triggers>
  <concurrentBuild>false</concurrentBuild>
  <builders>
    <hudson.tasks.Shell>
      <command>{escape(script)}</command>
      <configuredLocalRules/>
    </hudson.tasks.Shell>
  </builders>
  <publishers/>
  <buildWrappers>
    <org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper plugin="credentials-binding">
      <bindings>
        {binding("kaggle-api", "KAGGLE_USERNAME", "KAGGLE_KEY")}
        {binding("dockerhub-token", "DOCKERHUB_USER", "DOCKERHUB_TOKEN")}
      </bindings>
    </org.jenkinsci.plugins.credentialsbinding.impl.SecretBuildWrapper>
    <hudson.plugins.timestamper.TimestamperBuildWrapper plugin="timestamper"/>
  </buildWrappers>
</project>
"""


for name, desc, script, trig in [
    ("fa23-bcs-143-pipeline",
     "FA23-BCS-143: on every push, retrain on the new data batch (Kaggle GPU T4 x2), gate on accuracy, "
     "build/push the Docker image and redeploy the web app.",
     (root / "jenkins/build.sh").read_text(), True),
    ("fa23-bcs-143-initial-deploy",
     "FA23-BCS-143: one-time Part-I deployment of the first Kaggle training run (build-0).",
     (root / "jenkins/initial_deploy.sh").read_text(), False),
]:
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.xml").write_text(job(desc, script, trig), encoding="utf-8", newline="\n")
    print("wrote", d / "config.xml")
