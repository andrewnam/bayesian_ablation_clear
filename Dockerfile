FROM cc-yolo-base

RUN pip3 install --break-system-packages \
    torch --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --break-system-packages \
    numpy \
    scipy \
    pandas \
    pyarrow \
    scikit-learn \
    matplotlib \
    plotnine \
    mizani \
    einops \
    tqdm \
    ipython \
    notebook \
    jupyter \
    jupyterlab \
    frozendict \
    pyyaml \
    geomloss
