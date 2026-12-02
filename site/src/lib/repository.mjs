// One source of truth for tutorial links; the website has a separate publishing repository.
export const repositoryUrl = 'https://github.com/cbt12123/handmade-llm';
export const repositoryBranch = 'main';
export const repositoryTreeUrl = `${repositoryUrl}/tree/${repositoryBranch}`;
export const githubFileUrl = (source) => `${repositoryUrl}/blob/${repositoryBranch}/` + source.split('/').map(encodeURIComponent).join('/');
