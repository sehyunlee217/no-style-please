# Docker Basics 

### VM v.s Docker Containers 
- VM includes full OS (more resource heavy) compared to docker containers.
- Containers package an application with its runtime, dependencies, and environment so it runs consistently across machines.

Common reasons to use containers:

| Reason | Explanation |
|---|---|
| Reproducibility | Same app environment on your laptop, server, CI, or teammate’s machine. |
| Isolation | Dependencies inside the container do not pollute your host machine. |
| Easy setup | New users can run one Docker command instead of installing many tools manually. |
| Deployment | The same image can be tested locally and deployed to production. |
| Version control for environments | The Dockerfile documents how the environment is built. |
| Disposable environments | Containers can be stopped, removed, and recreated easily. |


## Useful Commands

| Long form | Short form |
|---|---|
| `docker image ls` | `docker images` |
| `docker image rm <image>` | `docker rmi <image>` |
| `docker image pull <image>:<tag>` | `docker pull <image>:<tag>` |
| `docker container ls -a` | `docker ps -a` |
| `docker container run <image>` | `docker run <image>` |
| `docker container rm <container>` | `docker rm <container>` |
| `docker container stop <container>` | `docker stop <container>` |
| `docker container exec <container>` | `docker exec <container>` |
| `docker kill <container> && docker rm <container>`|`docker rm --force <container>` |

| Other commands | Explanation |
|---|---|
| `docker search <image>` | Search for image on DockerHub |
| `docker ps -a \| grep <image name>` | Find image details in the terminal |
| `docker build . -t <image-name>` | build new docker container from image |



## Tags

| Tags | Explanation |
|---|---|
| `-d` | detached mode |
| `-it` | interactive + tty mode |
| `--name` | specify name of container | 
| `--rm` | remove automatically once container is stopped | 

## Writing Dockerfiles 

Example Python Scripting Dockerfile
```Dockerfile 
# Base Image
FROM python:3.11.15-trixie 
# Set directory in container 
WORKDIR /scripts 
# Copy file from whever the Dockerfile is run at. 
COPY hello.py . 
# Scripts to be run inside container 
RUN touch example.txt 
# Entry point for running CMD 
ENTRYPOINT ["python3"] 
# Executed when we call `docker run`
CMD ["hello.py"] 
```

### Example Workflow
```
$ docker build . -t pycontainer 
$ docker run --rm --name container1 pycontainer
>> hello world! 
```
- What happens above is the ENTRYPOINT + CMD is executed so `python3 hello.py`
- If we change our Dockerfile ```CMD ["python3", "hello.py"]```
- It will have the same effect for ```docker run``` but it now if we want to, we can run bash scripts because there is no default entry point. 

## Volumes 
- It is also possible to 
```Dockerfile

```